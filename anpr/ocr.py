"""Plate reading: PaddleOCR, crop preprocessing ke saath.

PaddleOCR install na ho to reader khamoshi se No Read deta hai,
system crash nahi hota — dashboard aur baaki pipeline chalte rehte hain.
Custom training ke liye apni plate crops par PaddleOCR train karke
model dir config mein de do.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from .models import PlateReading
from .sorting import clean_plate_text, extract_plate

log = logging.getLogger(__name__)


def preprocess_variants(crop: np.ndarray) -> list[np.ndarray]:
    """Ek crop ki kai saaf shaklein banao; OCR har ek par try hota hai."""
    if crop is None or crop.size == 0:
        return []
    h, w = crop.shape[:2]
    scale = max(1.0, 320 / max(w, 1))          # chhoti plate ko bara karo
    big = cv2.resize(crop, (int(w * scale), int(h * scale)),
                     interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0).apply(gray)
    _, thresh = cv2.threshold(clahe, 0, 255, cv2.THRESH_OTSU)
    return [big, cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)]


class PlateOCR:
    """Pehle PaddleOCR, na ho to RapidOCR (PaddleOCR ke hi models,
    ONNX par halke CPU route se). Dono na hon to No Read."""

    def __init__(self, lang: str = "en"):
        self._engine = None
        self._rapid = None
        self.engine_name = "none"
        self.available = False
        try:
            from paddleocr import PaddleOCR
            try:
                self._engine = PaddleOCR(lang=lang, use_textline_orientation=True)
            except TypeError:  # purana PaddleOCR version
                self._engine = PaddleOCR(lang=lang, use_angle_cls=True, show_log=False)
            self.available = True
            self.engine_name = "paddleocr"
            log.info("PaddleOCR ready")
            return
        except Exception as exc:
            log.warning("PaddleOCR available nahi: %s", exc)
        try:
            from rapidocr_onnxruntime import RapidOCR
            self._rapid = RapidOCR()
            self.available = True
            self.engine_name = "rapidocr-onnx (PaddleOCR models)"
            log.info("RapidOCR ready")
        except Exception as exc:
            log.warning("RapidOCR bhi available nahi: %s", exc)

    def _read_once(self, image: np.ndarray) -> PlateReading:
        if self._rapid is not None:
            try:
                output, _elapsed = self._rapid(image)
            except Exception as exc:
                log.warning("RapidOCR fail: %s", exc)
                return PlateReading("", 0.0)
            if not output:
                return PlateReading("", 0.0)
            texts = [line[1] for line in output]
            scores = [float(line[2]) for line in output]
            return PlateReading(extract_plate(" ".join(texts)),
                                float(sum(scores) / len(scores)))
        try:
            if hasattr(self._engine, "predict"):
                output = self._engine.predict(image)
                texts, scores = [], []
                for page in output or []:
                    data = page if isinstance(page, dict) else getattr(page, "json", {}).get("res", {})
                    texts += list(data.get("rec_texts", []))
                    scores += list(data.get("rec_scores", []))
            else:
                output = self._engine.ocr(image, cls=True)
                texts, scores = [], []
                for line in (output or [[]])[0] or []:
                    texts.append(line[1][0])
                    scores.append(float(line[1][1]))
        except Exception as exc:
            log.warning("OCR fail: %s", exc)
            return PlateReading("", 0.0)
        if not texts:
            return PlateReading("", 0.0)
        # Plate par sab se bara text aam tor par number hota hai;
        # tamam hisse jor kar format check sorting mein hota hai.
        joined = extract_plate(" ".join(texts))
        return PlateReading(joined, float(sum(scores) / len(scores)))

    def read(self, crop: np.ndarray) -> PlateReading:
        if not self.available:
            return PlateReading("", 0.0)
        best = PlateReading("", 0.0)
        for variant in preprocess_variants(crop):
            reading = self._read_once(variant)
            if reading.confidence > best.confidence and reading.text:
                best = reading
            if best.confidence >= 0.92:
                break
        return best
