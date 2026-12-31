# Training Report — Pakistani Plate YOLO

Date: 2026-12-30 · By Shahid Roshan

## Setup
- Base model: YOLO11n (Ultralytics, pretrained)
- Dataset: `dataset/pk-plates` — 699 images
  (99 real CC0 + 600 synthetic), train 485 / val 108 / test 106
- Epochs: 30 · Image size: 416 · Batch: 16 · Device: CPU
- Seed: 42 · Early-stopping patience: 12
- Training was interrupted once by a runtime restart at epoch 9 and
  resumed from the last checkpoint; no epochs were repeated or skipped.

## Results (held-out test set, 106 images)
| Metric | Value |
|---|---|
| Precision | 0.999 |
| Recall | 0.991 |
| mAP50 | 0.990 |
| mAP50-95 | 0.944 |

Final validation epoch: precision 0.999, recall 1.000, mAP50 1.000.

## Honest limits
- Test set is mostly synthetic (90/106), so these numbers are
  optimistic for real CCTV. Judge real-world performance on the
  real test images and on new footage from the target camera.
- Real portion is small (99 images). More real Pakistani CCTV data
  (with permission) is the top priority for the next version.
- OCR exact-plate accuracy on synthetic test crops: 13/15 (86.7%).
  Real-plate OCR text is not hand-labelled yet.

## Artifacts
- `models/plate_yolo.pt` — trained weights (PyTorch)
- `models/plate_yolo.onnx` — ONNX export for CPU deployment
- Reproduce: `python scripts/train_plate_yolo.py --epochs 30 --imgsz 416 --batch 16`
