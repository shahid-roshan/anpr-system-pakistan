# Models — har kaam ka model

| Kaam | Model | File | Source / License |
|---|---|---|---|
| Vehicle detection | YOLOv8n COCO (ONNX) | `vehicle_yolo.onnx` | Ultralytics YOLOv8, AGPL-3.0, via Hugging Face ThyaTechnology/yolov8-coco |
| Plate detection | YOLO26n plate (ONNX) | `plate_yolo.onnx` | ishaqinu/yolo26n-license-plate-detection, AGPL-3.0 |
| Plate reading (OCR) | PaddleOCR models via RapidOCR ONNX | (package) | PaddleOCR / RapidOCR, Apache-2.0 |
| Tracking | BoT-SORT (Ultralytics) / IoU fallback | config | Ultralytics |
| Seatbelt | YOLO11s-cls (ONNX) | `seatbelt_yolo.onnx` | RISEF/yolov11s-seatbelt, AGPL-3.0 |

## Rules
- Har model ka kaam alag hai; ek model sab kuch nahi karta.
- Seatbelt confidence kam ho to result `unknown` — jhoota violation nahi.
- Plate OCR shak wala ho to `Manual Review` — jhooti Verified nahi.
- Apna trained plate model `plate_yolo.pt` / `.onnx` par rakho,
  system khud utha lega (`scripts/train_plate_yolo.py`).
- Commercial use se pehle AGPL license lazmi check karo.

## Download dobara karna ho to
```bash
python scripts/download_models.py
```
