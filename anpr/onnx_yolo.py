"""YOLO ONNX inference (halka CPU route).

Jab PyTorch/Ultralytics available na ho, plate model ka ONNX version
onnxruntime se chalta hai. Output format YOLOv8/11/26 wala hai:
[1, 4+classes, anchors] — box center/size + class scores.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .models import Detection

log = logging.getLogger(__name__)


class OnnxYolo:
    def __init__(self, path: str, labels: list[str], imgsz: int = 640):
        self.labels = labels
        self.imgsz = imgsz
        self.session = None
        if not Path(path).exists():
            return
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(
                path, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            log.info("ONNX YOLO loaded: %s", path)
        except Exception as exc:
            log.warning("ONNX load fail (%s): %s", path, exc)

    @property
    def available(self) -> bool:
        return self.session is not None

    def predict(self, frame: np.ndarray, conf: float = 0.30) -> list[Detection]:
        if not self.available:
            return []
        h, w = frame.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (nw, nh))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        dx, dy = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        output = self.session.run(None, {self.input_name: blob})[0]
        if output.ndim == 3:
            output = output[0]                 # [4+C, N]
        if output.shape[0] < output.shape[1]:
            output = output.T                  # [N, 4+C]
        boxes, scores, class_ids = [], [], []
        for row in output:
            class_scores = row[4:]
            cid = int(np.argmax(class_scores))
            score = float(class_scores[cid])
            if score < conf:
                continue
            cx, cy, bw, bh = row[:4]
            x1 = (cx - bw / 2 - dx) / scale
            y1 = (cy - bh / 2 - dy) / scale
            x2 = (cx + bw / 2 - dx) / scale
            y2 = (cy + bh / 2 - dy) / scale
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(score)
            class_ids.append(cid)
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, conf, 0.45)
        out = []
        for i in np.array(keep).flatten():
            x, y, bw, bh = boxes[i]
            label = (self.labels[class_ids[i]]
                     if class_ids[i] < len(self.labels) else "plate")
            out.append(Detection(label, scores[i],
                                 (float(x), float(y), float(x + bw), float(y + bh))))
        return out
