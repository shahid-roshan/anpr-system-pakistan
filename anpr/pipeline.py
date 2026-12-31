"""Poori pipeline: frame -> detection -> zone -> tracking -> OCR ->
voting -> sorting -> storage. Dashboard aur CLI dono yehi istemal karte hain."""
from __future__ import annotations

import logging
from datetime import datetime

import cv2
import numpy as np

from .config import settings
from .detector import Detector
from .models import Detection, Result, Status
from .ocr import PlateOCR
from .sorting import classify, vote
from .storage import Storage
from .tracker import IoUTracker
from .zone import Zone

log = logging.getLogger(__name__)

STATUS_COLORS = {Status.VERIFIED: (0, 200, 0),
                 Status.MANUAL_REVIEW: (0, 165, 255),
                 Status.NO_READ: (0, 0, 220)}


def crop_box(frame: np.ndarray, box: tuple, pad: float = 0.08) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    return frame[y1:y2, x1:x2]


def _inside(inner: Detection, outer: Detection) -> bool:
    cx, cy = inner.center
    x1, y1, x2, y2 = outer.box
    return x1 <= cx <= x2 and y1 <= cy <= y2


class Pipeline:
    def __init__(self, zone_points: list | None = None):
        self.detector = Detector()
        self.ocr = PlateOCR()
        self.storage = Storage()
        self.zone = Zone(zone_points or settings.zone)
        self._iou_tracker = IoUTracker()
        self._plate_tracker = IoUTracker()
        # track_id -> chalti hui readings, voting ke liye
        self._pending: dict[int, dict] = {}

    def status(self) -> dict:
        return {**self.detector.status, "ocr_engine": self.ocr.engine_name,
                "tracker": settings.tracker_backend}

    # ---- ek frame ----
    def process_frame(self, frame: np.ndarray, annotate: bool = True):
        h, w = frame.shape[:2]
        if settings.tracker_backend == "botsort":
            vehicles = self.detector.vehicles_tracked(frame)
            if not vehicles:  # tracking khali ho to aam detection + IoU
                vehicles = self._iou_tracker.update(self.detector.vehicles(frame))
        else:
            vehicles = self._iou_tracker.update(self.detector.vehicles(frame))

        plates = [p for p in self.detector.plates(frame)
                  if self.zone.contains(p.center, w, h)]
        # Vehicle track na mile to plate ko khud track karo,
        # taake video mein ek gaari ka ek hi final result bane.
        plates = self._plate_tracker.update(plates)

        frame_results = []
        for plate in plates:
            vehicle = next((v for v in vehicles if _inside(plate, v)), None)
            track_id = (vehicle.track_id if vehicle and vehicle.track_id is not None
                            else plate.track_id)
            crop = crop_box(frame, plate.box)
            reading = self.ocr.read(crop)
            seatbelt = (self.detector.seatbelt(crop_box(frame, vehicle.box, 0))
                        if vehicle else "unknown")
            result = Result(
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                track_id=track_id,
                plate_text=reading.text,
                confidence=reading.confidence,
                status=classify(reading.text, reading.confidence,
                                settings.verified_conf, settings.review_conf),
                vehicle_class=vehicle.label if vehicle else "",
                plate_box=plate.box,
                seatbelt=seatbelt,
            )
            frame_results.append((result, crop, vehicle, plate))

        annotated = self._annotate(frame, vehicles, frame_results) if annotate else frame
        return annotated, frame_results

    def _annotate(self, frame, vehicles, frame_results):
        out = self.zone.draw(frame.copy())
        for v in vehicles:
            x1, y1, x2, y2 = [int(n) for n in v.box]
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 180, 0), 2)
            cv2.putText(out, f"{v.label} #{v.track_id}", (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 0), 2)
        for result, _crop, _vehicle, plate in frame_results:
            x1, y1, x2, y2 = [int(n) for n in plate.box]
            color = STATUS_COLORS[result.status]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
            label = result.plate_text or result.status.value
            cv2.putText(out, label, (x1, y2 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return out

    # ---- image: har plate ka final result foran save ----
    def process_image(self, frame: np.ndarray):
        annotated, frame_results = self.process_frame(frame)
        saved = [self.storage.add(r, crop) for r, crop, _v, _p in frame_results]
        return annotated, saved

    # ---- video / RTSP: track-wise voting, gaari jaye to final save ----
    def process_video(self, source, max_frames: int | None = None,
                      on_frame=None) -> list[Result]:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Source khul nahi saka: {source}")
        saved: list[Result] = []
        index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or (max_frames and index >= max_frames):
                    break
                index += 1
                if index % settings.frame_skip:
                    continue
                annotated, frame_results = self.process_frame(frame)
                for result, crop, _v, _p in frame_results:
                    key = result.track_id if result.track_id is not None else -index
                    slot = self._pending.setdefault(
                        key, {"readings": [], "best_crop": crop,
                              "best_area": 0, "last": result, "seen": index})
                    from .models import PlateReading
                    slot["readings"].append(PlateReading(result.plate_text,
                                                         result.confidence))
                    area = crop.shape[0] * crop.shape[1]
                    if area > slot["best_area"]:   # sab se bari/saaf crop rakho
                        slot["best_area"], slot["best_crop"] = area, crop
                    slot["last"], slot["seen"] = result, index
                # jo track 30 frames se nazar nahi aaya, usay finalize karo
                for key in [k for k, s in self._pending.items()
                            if index - s["seen"] > 30]:
                    saved.append(self._finalize(key))
                if on_frame:
                    on_frame(annotated)
        finally:
            cap.release()
        for key in list(self._pending):
            saved.append(self._finalize(key))
        return saved

    def _finalize(self, key: int) -> Result:
        slot = self._pending.pop(key)
        best = vote(slot["readings"])
        result: Result = slot["last"]
        result.plate_text = best.text
        result.confidence = best.confidence
        result.status = classify(best.text, best.confidence,
                                 settings.verified_conf, settings.review_conf)
        result.readings = slot["readings"]
        return self.storage.add(result, slot["best_crop"])
