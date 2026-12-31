# ANPR System — CCTV Number Plate Reader

**By Shahid Roshan** · Python · FastAPI · YOLO · PaddleOCR · BoT-SORT · OpenCV

CCTV camera se gaari detect karo, number plate parho, har gaari ka
ek saaf record banao — Verified / Manual Review / No Read sorting,
live dashboard, CSV logs aur plate crops ke saath.

## Live demo
https://shahid-roshan.github.io/anpr-system-pakistan/ — real-traffic demo video, metrics and how it works.

## Features
- YOLO vehicle detection (car, motorcycle, bus, truck)
- YOLO number plate detection (custom model ready)
- BoT-SORT tracking — ek gaari, ek record, duplicate nahi
- Custom detection zone (polygon)
- PaddleOCR plate reading, crop preprocessing + multi-frame voting
- Smart sorting: ✅ Verified · 🟠 Manual Review · 🔴 No Read
- Live dashboard, image/video upload, RTSP CCTV stream
- CSV log download, har result ka plate crop
- Seatbelt violation module (optional model, plate se linked)
- CLI mode, Docker, unit tests

## Quick start
```bash
./run.sh                  # Linux/Mac  (Windows: run.bat)
# browser mein kholo: http://localhost:8000
```

AI models ke liye (YOLO + PaddleOCR):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ai.txt
python scripts/download_models.py
```
Model na ho to bhi dashboard chalta hai (fallback detector, No Read status).

## CLI
```bash
python -m anpr.cli --source samples/sample_car.jpg --out annotated.jpg
python -m anpr.cli --source video.mp4 --out annotated.mp4
python -m anpr.cli --source rtsp://user:pass@192.168.1.10:554/stream
python scripts/make_sample.py   # test sample banao
```

## Tests
```bash
pip install pytest httpx
pytest -q
```

## Structure
```
anpr/        pipeline, detector, ocr, tracker, zone, sorting, storage, cli
app.py       FastAPI backend + dashboard API
static/      dashboard page
docs/        ARCHITECTURE.md — planning, design, testing, deployment, maintenance
GUIDE-Roman-Urdu.md — Roman Urdu mein poori samajh
data/        crops + CSV logs (runtime par bante hain)
models/      yolo11n.pt, plate_yolo.pt, seatbelt_yolo.pt (optional)
```

## Models (har kaam ka model)
Vehicle YOLOv8n COCO · Plate YOLO26n · OCR PaddleOCR/RapidOCR ·
Tracking BoT-SORT · Seatbelt YOLO11s-cls — tafseel `models/MODELS.md`.
Sab ONNX hain, CPU par chalte hain: `python scripts/download_models.py`

## Pakistani plates dataset
`dataset/pk-plates/` — 699 images (99 real CC0 + 600 synthetic),
train/val/test split, OCR crops + labels, dataset card aur stats.
Tafseel: `dataset/pk-plates/DATASET_CARD.md`

## Apna model train karna
```bash
pip install ultralytics
python scripts/train_plate_yolo.py --epochs 100
python scripts/evaluate.py   # test set par asal numbers
```
Best weights khud `models/plate_yolo.pt` + `.onnx` par aa jate hain.

## Trained model results (test set, 106 images)
Precision 0.999 · Recall 0.991 · mAP50 0.990 · mAP50-95 0.944
Full report: `docs/TRAINING_REPORT.md` (test set is mostly synthetic,
so real CCTV performance must be judged on real footage).

## Note
Accuracy camera, plate size, roshni aur training data par depend karti hai.
Apne labeled test set par poori plate sahi parhne ki sharah gin kar measure karo.
Plate data hassas hai — ijazat ke baghair footage use na karo, logs mehfooz rakho.
Ultralytics YOLO AGPL-3.0 license par hai; commercial use se pehle license check karo.
