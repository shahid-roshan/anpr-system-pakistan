"""Central configuration. Har setting ek jagah, taake camera ya model
badalte waqt poora code na chhoona pare."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    # Models
    vehicle_model: str = os.getenv("ANPR_VEHICLE_MODEL", str(BASE_DIR / "models" / "yolo11n.pt"))
    plate_model: str = os.getenv("ANPR_PLATE_MODEL", str(BASE_DIR / "models" / "plate_yolo.pt"))
    seatbelt_model: str = os.getenv("ANPR_SEATBELT_MODEL", str(BASE_DIR / "models" / "seatbelt_yolo.pt"))
    device: str = os.getenv("ANPR_DEVICE", "cpu")

    # Detection
    vehicle_conf: float = 0.35
    plate_conf: float = 0.30
    vehicle_classes: tuple = ("car", "motorcycle", "bus", "truck")
    frame_skip: int = 3            # har 3rd frame process karo (CPU friendly)
    tracker_backend: str = os.getenv("ANPR_TRACKER", "botsort")  # botsort | iou

    # Detection zone: normalized (x, y) points, frame ke size se azad.
    # Default: neeche wala 60% hissa, jahan plate aam tor par bari dikhti hai.
    zone: list = field(default_factory=lambda: [(0.05, 0.40), (0.95, 0.40), (0.95, 0.98), (0.05, 0.98)])

    # OCR / sorting thresholds
    verified_conf: float = 0.85
    review_conf: float = 0.50

    # Storage
    data_dir: Path = BASE_DIR / "data"
    crops_dir: Path = BASE_DIR / "data" / "crops"
    logs_dir: Path = BASE_DIR / "data" / "logs"

    def ensure_dirs(self) -> None:
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
