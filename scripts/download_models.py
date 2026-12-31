"""Har kaam ka model download karo (ONNX, CPU par chalta hai):
- Vehicle: YOLOv8n COCO
- Plate: YOLO26n license plate
- Seatbelt: YOLO11s-cls seatbelt classifier
OCR package se aata hai (rapidocr-onnxruntime / paddleocr).
License: YOLO models AGPL-3.0 — commercial use se pehle check karo.
"""
import shutil
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
MODELS.mkdir(exist_ok=True)

DOWNLOADS = [
    ("ThyaTechnology/yolov8-coco", "yolov8n_coco128.onnx", "vehicle_yolo.onnx"),
    ("ishaqinu/yolo26n-license-plate-detection", "alpr_26n.onnx", "plate_yolo.onnx"),
    ("RISEF/yolov11s-seatbelt", "weights/best.onnx", "seatbelt_yolo.onnx"),
]


def main():
    from huggingface_hub import hf_hub_download
    for repo, filename, dest in DOWNLOADS:
        target = MODELS / dest
        if target.exists():
            print("Pehle se hai:", dest)
            continue
        path = hf_hub_download(repo_id=repo, filename=filename)
        shutil.copy(path, target)
        print("Download ho gaya:", dest)


if __name__ == "__main__":
    main()
