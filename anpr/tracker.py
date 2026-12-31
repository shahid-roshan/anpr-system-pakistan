"""IoU tracker fallback.

Asal tracking BoT-SORT se hoti hai (detector.vehicles_tracked).
Ye halka tracker tab kaam aata hai jab YOLO tracking available na ho,
ya sirf plate boxes track karne hon.
"""
from __future__ import annotations

from .models import Detection


def iou(a: tuple, b: tuple) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.30, max_missed: int = 15):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: dict[int, dict] = {}   # id -> {box, missed}

    def update(self, detections: list[Detection]) -> list[Detection]:
        unmatched = set(self._tracks)
        for det in detections:
            best_id, best_iou = None, self.iou_threshold
            for tid in unmatched:
                score = iou(det.box, self._tracks[tid]["box"])
                if score > best_iou:
                    best_id, best_iou = tid, score
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            det.track_id = best_id
            self._tracks[best_id] = {"box": det.box, "missed": 0}
            unmatched.discard(best_id)
        for tid in list(unmatched):
            self._tracks[tid]["missed"] += 1
            if self._tracks[tid]["missed"] > self.max_missed:
                del self._tracks[tid]
        return detections
