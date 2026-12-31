"""Pakistani plates par apna YOLO train karo (GPU/Colab par best).

    pip install ultralytics
    python scripts/train_plate_yolo.py --epochs 100

Train ke baad best weights models/plate_yolo.pt par copy hote hain
aur ONNX export bhi banta hai. Test set par metrics print hote hain.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    # data.yaml runtime par absolute path ke saath banao (har PC par chale)
    data_dir = ROOT / "dataset" / "pk-plates"
    runtime_yaml = ROOT / "runs" / "data.yaml"
    runtime_yaml.parent.mkdir(exist_ok=True)
    runtime_yaml.write_text(
        f"path: {data_dir}\ntrain: images/train\nval: images/val\n"
        "test: images/test\nnames:\n  0: number_plate\n")

    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(data=str(runtime_yaml),
                epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                project=str(ROOT / "runs"), name="pk-plate",
                patience=12, seed=42, workers=2, device='cpu')
    metrics = model.val(data=str(runtime_yaml),
                        split="test")
    print("Test mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)
    best = ROOT / "runs" / "pk-plate" / "weights" / "best.pt"
    shutil.copy(best, ROOT / "models" / "plate_yolo.pt")
    YOLO(str(best)).export(format="onnx", imgsz=args.imgsz)
    exported = best.with_suffix(".onnx")
    if exported.exists():
        shutil.copy(exported, ROOT / "models" / "plate_yolo.onnx")
    print("Models ready: models/plate_yolo.pt + .onnx")


if __name__ == "__main__":
    main()
