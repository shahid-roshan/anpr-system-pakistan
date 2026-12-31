"""Models ko test set par napo — dawa nahi, number.

- Plate detection: real test images par precision/recall (IoU >= 0.5)
- OCR: synthetic test crops par exact plate accuracy
- Vehicle + seatbelt: models load aur run hote hain ya nahi
Output: dataset/pk-plates/evaluation.json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anpr.detector import Detector
from anpr.ocr import PlateOCR
from anpr.tracker import iou

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "pk-plates"


def plate_detection(detector: Detector, split="test", real_only=True) -> dict:
    tp = fp = fn = images = 0
    for img_path in sorted((DATA / "images" / split).glob("*.jpg")):
        if real_only and not img_path.name.startswith("real_"):
            continue
        frame = cv2.imread(str(img_path))
        h, w = frame.shape[:2]
        truth = []
        for line in (DATA / "labels" / split / (img_path.stem + ".txt")).read_text().splitlines():
            if line.strip():
                _, cx, cy, bw, bh = [float(v) for v in line.split()]
                truth.append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h))
        predicted = detector.plates(frame)
        images += 1
        matched = set()
        for pred in predicted:
            best, best_iou = None, 0.5
            for i, box in enumerate(truth):
                if i not in matched and iou(pred.box, box) >= best_iou:
                    best, best_iou = i, iou(pred.box, box)
            if best is None:
                fp += 1
            else:
                matched.add(best)
                tp += 1
        fn += len(truth) - len(matched)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"images": images, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 3), "recall": round(recall, 3)}


def ocr_accuracy(ocr: PlateOCR, limit=15) -> dict:
    rows = [r for r in csv.DictReader(open(DATA / "ocr" / "labels.csv"))
            if r["split"] == "test" and r["plate_text"]][:limit]
    correct = 0
    for row in rows:
        crop = cv2.imread(str(DATA / "ocr" / "test" / row["crop_file"]))
        reading = ocr.read(crop)
        if reading.text.replace("-", "") == row["plate_text"].replace("-", ""):
            correct += 1
    return {"crops": len(rows), "exact_correct": correct,
            "exact_accuracy": round(correct / len(rows), 3) if rows else 0.0}


def main() -> None:
    detector = Detector()
    ocr = PlateOCR()
    report = {
        "models": {**detector.status, "ocr_engine": ocr.engine_name},
        "plate_detection_real_test": plate_detection(detector),
        "plate_detection_all_test": plate_detection(detector, real_only=False),
        "ocr_synthetic_test": ocr_accuracy(ocr),
    }
    (DATA / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
