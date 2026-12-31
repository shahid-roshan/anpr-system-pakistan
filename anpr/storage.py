"""Results save karna: CSV log + plate crops.

Har result ke saath crop lazmi hai — bina saboot ke plate number
par bharosa nahi karna chahiye, khaas kar Manual Review mein.
"""
from __future__ import annotations

import csv
import threading
from pathlib import Path

import cv2
import numpy as np

from .config import settings
from .models import Result

CSV_FIELDS = ["timestamp", "track_id", "plate_text", "confidence", "status",
              "vehicle_class", "plate_box", "crop_file", "seatbelt"]


class Storage:
    def __init__(self):
        settings.ensure_dirs()
        self.csv_path = settings.logs_dir / "results.csv"
        self._lock = threading.Lock()
        self.results: list[Result] = []

    def save_crop(self, crop: np.ndarray, result: Result) -> str:
        if crop is None or crop.size == 0:
            return ""
        import uuid
        stamp = result.timestamp.replace(":", "-").replace(" ", "_")
        name = (f"{stamp}_track{result.track_id or 0}_"
                f"{result.plate_text or 'noread'}_{uuid.uuid4().hex[:6]}.jpg")
        path = settings.crops_dir / name
        cv2.imwrite(str(path), crop)
        return name

    def add(self, result: Result, crop: np.ndarray | None = None) -> Result:
        if crop is not None:
            result.crop_file = self.save_crop(crop, result)
        with self._lock:
            self.results.append(result)
            new_file = not self.csv_path.exists()
            with open(self.csv_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(result.to_row())
        return result

    def stats(self) -> dict:
        counts = {"Verified": 0, "Manual Review": 0, "No Read": 0}
        for r in self.results:
            counts[r.status.value] += 1
        return {"total": len(self.results), **counts}
