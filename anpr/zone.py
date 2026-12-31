"""Detection zone: sirf polygon ke andar wali plates parhi jati hain."""
from __future__ import annotations

import cv2
import numpy as np


class Zone:
    def __init__(self, normalized_points: list):
        if len(normalized_points) < 3:
            raise ValueError("Zone ke liye kam az kam 3 points chahiye")
        self.points = [(float(x), float(y)) for x, y in normalized_points]

    def polygon_px(self, frame_w: int, frame_h: int) -> np.ndarray:
        return np.array(
            [[int(x * frame_w), int(y * frame_h)] for x, y in self.points],
            dtype=np.int32,
        )

    def contains(self, point: tuple, frame_w: int, frame_h: int) -> bool:
        poly = self.polygon_px(frame_w, frame_h)
        return cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False) >= 0

    def draw(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        poly = self.polygon_px(w, h)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], (0, 180, 255))
        frame = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)
        cv2.polylines(frame, [poly], True, (0, 180, 255), 2)
        cv2.putText(frame, "DETECTION ZONE", (poly[0][0] + 8, poly[0][1] + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
        return frame
