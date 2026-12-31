"""Pakistani plates dataset banao — professional tareeqay se.

Sources:
1. Real: Kaggle "Pakistani Number Plates YOLOv11" (CC0, 100 images,
   YOLO labels) — dataset/raw/ mein download shuda.
2. Synthetic: apni generated Pakistani-style plates (600 images),
   exact OCR labels ke saath. Real data kam hai, synthetic usay
   mazboot karta hai; test set mein real images alag ginay jate hain.

Rules:
- Real images base-photo ke hisaab se split (augmented copies ek hi
  split mein, taake train/test leakage na ho).
- Har label validate: box [0,1] ke andar, image parhi jaye.
- Duplicate images hash se hatao.
- Output: dataset/pk-plates/{images,labels}/{train,val,test},
  ocr crops + labels.csv, data.yaml, stats.json, sample_grid.jpg
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import shutil
import string
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "dataset" / "raw" / "kaggle_pk" / "PAKISTANI-NUMBER-PLATE-YOLO"
OUT = ROOT / "dataset" / "pk-plates"
rng = random.Random(42)

CITIES = ["LAHORE", "KARACHI", "PESHAWAR", "ISLAMABAD", "QUETTA",
          "ABBOTTABAD", "RAWALPINDI", "MULTAN", "FAISALABAD", "HYDERABAD"]
# style: (plate bg, text color, strip color)
STYLES = [((245, 245, 245), (20, 20, 20), (0, 120, 0)),      # Punjab style
          ((245, 245, 245), (160, 60, 0), (180, 90, 0)),     # Sindh style
          ((30, 30, 30), (240, 240, 240), (0, 120, 0)),      # black plate
          ((240, 240, 200), (20, 20, 120), (0, 100, 160)),   # ICT style
          ((245, 245, 245), (0, 0, 160), (0, 0, 160))]       # KPK style


def plate_text() -> str:
    letters = "".join(rng.choices(string.ascii_uppercase, k=rng.choice([2, 3, 3])))
    digits = "".join(rng.choices(string.digits, k=rng.choice([3, 4, 4])))
    return f"{letters}-{digits}"


def make_plate_patch(text: str, city: str, style) -> np.ndarray:
    bg, fg, strip = style
    patch = np.full((110, 440, 3), bg, np.uint8)
    cv2.rectangle(patch, (0, 0), (439, 109), fg, 4)
    cv2.rectangle(patch, (0, 0), (54, 109), strip, -1)
    cv2.putText(patch, city, (150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, fg, 2)
    cv2.putText(patch, text, (72, 92), cv2.FONT_HERSHEY_SIMPLEX, 1.85, fg, 5)
    return patch


def synthetic_scene() -> tuple[np.ndarray, tuple, str]:
    """CCTV jaisa scene: road, gaari ka peeche wala hissa, plate.
    Plate perspective warp ke saath lagti hai, label box exact hota hai."""
    w, h = 960, 540
    night = rng.random() < 0.25
    img = np.full((h, w, 3), (45, 45, 45) if night else (95, 95, 95), np.uint8)
    cv2.rectangle(img, (0, 0), (w, 150), (60, 55, 45) if night else (150, 135, 110), -1)
    for x in range(0, w, 120):  # road markings
        cv2.line(img, (x, 500), (x + 60, 500), (220, 220, 220), 5)
    car_w, car_h = rng.randint(420, 560), rng.randint(240, 300)
    cx = rng.randint(60, w - car_w - 60)
    cy = rng.randint(150, h - car_h - 30)
    car_color = tuple(rng.randint(30, 200) for _ in range(3))
    cv2.rectangle(img, (cx, cy), (cx + car_w, cy + car_h), car_color, -1)
    cv2.rectangle(img, (cx + 40, cy - 70), (cx + car_w - 40, cy + 10), car_color, -1)
    cv2.rectangle(img, (cx + 60, cy - 55), (cx + car_w - 60, cy), (190, 210, 225), -1)
    for wx in (cx + 70, cx + car_w - 70):
        cv2.circle(img, (wx, cy + car_h), 42, (15, 15, 15), -1)
    for lx in (cx + 25, cx + car_w - 65):  # lights
        cv2.rectangle(img, (lx, cy + 60), (lx + 40, cy + 92),
                      (60, 60, 230) if not night else (120, 120, 255), -1)

    text, city, style = plate_text(), rng.choice(CITIES), rng.choice(STYLES)
    patch = make_plate_patch(text, city, style)
    pw = int(car_w * rng.uniform(0.34, 0.44))
    ph = int(pw * 110 / 440)
    px = cx + (car_w - pw) // 2 + rng.randint(-30, 30)
    py = cy + int(car_h * rng.uniform(0.45, 0.62))
    skew = rng.randint(-14, 14)
    src = np.float32([[0, 0], [440, 0], [440, 110], [0, 110]])
    dst = np.float32([[px, py], [px + pw, py + skew],
                      [px + pw, py + ph + skew], [px, py + ph]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(patch, matrix, (w, h))
    mask = cv2.warpPerspective(np.full((110, 440), 255, np.uint8), matrix, (w, h))
    img[mask > 0] = warped[mask > 0]
    x1, y1 = dst.min(axis=0)
    x2, y2 = dst.max(axis=0)

    # CCTV wali kharabiyan: blur, noise, barish, roshni
    if rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    if rng.random() < 0.30:
        noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 9, img.shape)
        img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.20:  # barish
        for _ in range(220):
            x, y = rng.randint(0, w), rng.randint(0, h)
            cv2.line(img, (x, y), (x - 3, y + 14), (200, 200, 200), 1)
    if night:
        img = np.clip(img.astype(float) * 0.75, 0, 255).astype(np.uint8)
    return img, (float(x1), float(y1), float(x2), float(y2)), text


def yolo_line(box, w, h) -> str:
    x1, y1, x2, y2 = box
    return (f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")


def valid_label(path: Path) -> bool:
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    if not lines:
        return False
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            return False
        vals = [float(v) for v in parts[1:]]
        if not all(0.0 <= v <= 1.0 for v in vals):
            return False
    return True


def split_of(index: int, total: int) -> str:
    frac = index / max(total, 1)
    return "train" if frac < 0.70 else ("val" if frac < 0.85 else "test")


def main(synthetic_count: int = 600) -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        (OUT / "ocr" / split).mkdir(parents=True)
    stats = {"real": {}, "synthetic": {}, "rejected": 0, "duplicates": 0}
    ocr_rows = []

    # ---- Real data (CC0), base photo ke hisaab se group split ----
    groups: dict[str, list[Path]] = {}
    for img_path in sorted((RAW / "images").glob("*.jpg")):
        base = re.sub(r"\.rf\.[0-9a-f]+$", "", img_path.stem)
        base = re.sub(r"^[0-9a-f]{8}-", "", base)
        groups.setdefault(base, []).append(img_path)
    group_names = sorted(groups)
    rng.shuffle(group_names)
    seen_hashes = set()
    for gi, base in enumerate(group_names):
        split = split_of(gi, len(group_names))
        for img_path in groups[base]:
            label = RAW / "labels" / (img_path.stem + ".txt")
            if not label.exists():
                label = next((RAW / "labels").glob(img_path.stem + "*.txt"), label)
            digest = hashlib.md5(img_path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                stats["duplicates"] += 1
                continue
            seen_hashes.add(digest)
            frame = cv2.imread(str(img_path))
            if frame is None or not label.exists() or not valid_label(label):
                stats["rejected"] += 1
                continue
            name = f"real_{img_path.name}"
            shutil.copy(img_path, OUT / "images" / split / name)
            shutil.copy(label, OUT / "labels" / split / (Path(name).stem + ".txt"))
            stats["real"][split] = stats["real"].get(split, 0) + 1
            # OCR crop (text abhi unknown — pseudo-label baad mein, manual check)
            h, w = frame.shape[:2]
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                _, cx, cy, bw, bh = [float(v) for v in line.split()]
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if crop.size:
                    crop_name = f"real_{img_path.stem}.jpg"
                    cv2.imwrite(str(OUT / "ocr" / split / crop_name), crop)
                    ocr_rows.append([split, crop_name, "", "real_unlabelled"])

    # ---- Synthetic data, exact OCR labels ----
    for i in range(synthetic_count):
        split = split_of(i, synthetic_count)
        img, box, text = synthetic_scene()
        name = f"syn_{i:04d}.jpg"
        cv2.imwrite(str(OUT / "images" / split / name), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        (OUT / "labels" / split / f"syn_{i:04d}.txt").write_text(
            yolo_line(box, img.shape[1], img.shape[0]) + "\n")
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.imwrite(str(OUT / "ocr" / split / name), img[y1:y2, x1:x2])
        ocr_rows.append([split, name, text, "synthetic_exact"])
        stats["synthetic"][split] = stats["synthetic"].get(split, 0) + 1

    with open(OUT / "ocr" / "labels.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "crop_file", "plate_text", "label_source"])
        writer.writerows(ocr_rows)

    (OUT / "data.yaml").write_text(
        f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: number_plate\n")
    stats["total"] = {
        s: stats["real"].get(s, 0) + stats["synthetic"].get(s, 0)
        for s in ("train", "val", "test")}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))

    # Sample grid: pehli 12 train images labels ke saath
    tiles = []
    for img_path in sorted((OUT / "images" / "train").glob("*.jpg"))[:12]:
        frame = cv2.imread(str(img_path))
        label = OUT / "labels" / "train" / (img_path.stem + ".txt")
        h, w = frame.shape[:2]
        for line in label.read_text().splitlines():
            if line.strip():
                _, cx, cy, bw, bh = [float(v) for v in line.split()]
                cv2.rectangle(frame, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)),
                              (int((cx + bw / 2) * w), int((cy + bh / 2) * h)),
                              (0, 220, 0), 3)
        tiles.append(cv2.resize(frame, (320, 200)))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
    cv2.imwrite(str(OUT / "sample_grid.jpg"), grid)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
