"""Detection: YOLO vehicle + YOLO plate, contour fallback ke saath.

- Vehicle: COCO pretrained YOLO (car/motorcycle/bus/truck ready-made hain)
- Plate: custom trained YOLO (models/plate_yolo.pt). Apna model train
  karke yahan rakh do, code badalne ki zaroorat nahi.
- Plate model na ho to OpenCV contour fallback plate-jaisi shaklein
  dhoondta hai, taake system demo/test mein bhi chale.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .config import BASE_DIR, settings

BASE_MODELS = BASE_DIR / "models"
COCO_LABELS = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]


class SeatbeltClassifier:
    """YOLO11s-cls ONNX: driver crop -> no_seatbelt / seat_belt.
    Confidence kam ho to 'unknown' — jhoota violation kabhi nahi."""

    def __init__(self, path: str):
        self.session = None
        if Path(path).exists():
            try:
                import onnxruntime as ort
                self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
                self.input_name = self.session.get_inputs()[0].name
                log.info("Seatbelt ONNX loaded: %s", path)
            except Exception as exc:
                log.warning("Seatbelt ONNX load fail: %s", exc)

    @property
    def available(self) -> bool:
        return self.session is not None

    def predict(self, crop) -> str:
        if not self.available or crop is None or crop.size == 0:
            return "unknown"
        img = cv2.resize(crop, (224, 224))[:, :, ::-1].astype("float32") / 255.0
        x = np.ascontiguousarray(img.transpose(2, 0, 1)[None])
        logits = self.session.run(None, {self.input_name: x})[0][0]
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        best = int(np.argmax(probs))
        if probs[best] < 0.65:
            return "unknown"
        return "not_worn" if best == 0 else "worn"
from .models import Detection

log = logging.getLogger(__name__)


def _load_yolo(path: str):
    if not Path(path).exists():
        log.warning("Model nahi mila: %s", path)
        return None
    try:
        from ultralytics import YOLO
        model = YOLO(path)
        log.info("YOLO loaded: %s", path)
        return model
    except Exception as exc:
        log.warning("YOLO load fail (%s): %s", path, exc)
        return None


class Detector:
    def __init__(self):
        self.vehicle_model = _load_yolo(settings.vehicle_model)
        self.plate_model = _load_yolo(settings.plate_model)
        self.seatbelt_model = _load_yolo(settings.seatbelt_model)
        # Halka CPU route: har model ka ONNX version
        from .onnx_yolo import OnnxYolo
        self.plate_onnx = OnnxYolo(
            str(Path(settings.plate_model).with_suffix(".onnx")), labels=["plate"])
        self.vehicle_onnx = OnnxYolo(
            str(BASE_MODELS / "vehicle_yolo.onnx"), labels=COCO_LABELS)
        self.seatbelt_onnx = SeatbeltClassifier(
            str(BASE_MODELS / "seatbelt_yolo.onnx"))

    @property
    def status(self) -> dict:
        return {
            "vehicle_yolo": self.vehicle_model is not None,
            "vehicle_yolo_onnx": self.vehicle_onnx.available,
            "seatbelt_onnx": self.seatbelt_onnx.available,
            "plate_yolo": self.plate_model is not None,
            "plate_yolo_onnx": self.plate_onnx.available,
            "seatbelt_yolo": self.seatbelt_model is not None,
            "plate_fallback": self.plate_model is None and not self.plate_onnx.available,
        }

    def _predict(self, model, frame, conf, wanted=None) -> list[Detection]:
        results = model.predict(frame, conf=conf, device=settings.device, verbose=False)
        out = []
        for r in results:
            for box in r.boxes:
                label = r.names[int(box.cls)]
                if wanted and label not in wanted:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                out.append(Detection(label, float(box.conf), (x1, y1, x2, y2)))
        return out

    def vehicles(self, frame) -> list[Detection]:
        if self.vehicle_model is not None:
            return self._predict(self.vehicle_model, frame, settings.vehicle_conf,
                                 wanted=set(settings.vehicle_classes))
        if self.vehicle_onnx.available:
            return [d for d in self.vehicle_onnx.predict(frame, settings.vehicle_conf)
                    if d.label in settings.vehicle_classes]
        return []

    def vehicles_tracked(self, frame) -> list[Detection]:
        """BoT-SORT tracking ke saath vehicles. Ultralytics ka built-in
        tracker istemal hota hai (botsort.yaml)."""
        if self.vehicle_model is None:
            return []
        results = self.vehicle_model.track(
            frame, conf=settings.vehicle_conf, device=settings.device,
            tracker="botsort.yaml", persist=True, verbose=False)
        out = []
        for r in results:
            if r.boxes.id is None:
                continue
            for box, tid in zip(r.boxes, r.boxes.id):
                label = r.names[int(box.cls)]
                if label not in settings.vehicle_classes:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                out.append(Detection(label, float(box.conf), (x1, y1, x2, y2),
                                     track_id=int(tid)))
        return out

    def plates(self, frame) -> list[Detection]:
        if self.plate_model is not None:
            return self._predict(self.plate_model, frame, settings.plate_conf)
        if self.plate_onnx.available:
            found = self.plate_onnx.predict(frame, settings.plate_conf)
            if found:
                return found
        return self._plates_contour(frame)

    def _plates_contour(self, frame) -> list[Detection]:
        """Fallback: plate jaisi chakor shaklein (aspect ratio 2-5)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.bilateralFilter(gray, 11, 17, 17), 30, 200)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        frame_area = frame.shape[0] * frame.shape[1]
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:15]:
            x, y, w, h = cv2.boundingRect(cnt)
            if h == 0 or not (2.0 <= w / h <= 5.5):
                continue
            if not (0.0005 * frame_area <= w * h <= 0.08 * frame_area):
                continue
            out.append(Detection("plate", 0.40, (float(x), float(y), float(x + w), float(y + h))))
        # NMS: overlapping boxes mein se sab se bara rakho, duplicate hatao
        from .tracker import iou
        kept: list[Detection] = []
        for det in sorted(out, key=lambda d: d.area, reverse=True):
            if all(iou(det.box, k.box) < 0.30 for k in kept):
                kept.append(det)
        return kept[:5]

    def seatbelt(self, vehicle_crop) -> str:
        """Optional seatbelt model: classes 'seatbelt' / 'no_seatbelt'.
        Model na ho to 'unknown' — jhoota violation kabhi nahi."""
        if vehicle_crop is None or vehicle_crop.size == 0:
            return "unknown"
        if self.seatbelt_model is None:
            return self.seatbelt_onnx.predict(vehicle_crop)
        found = self._predict(self.seatbelt_model, vehicle_crop, 0.40)
        labels = {d.label.lower() for d in found}
        if "no_seatbelt" in labels:
            return "not_worn"
        if "seatbelt" in labels:
            return "worn"
        return "unknown"
