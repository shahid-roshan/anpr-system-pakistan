"""Data structures jo poore system mein istemal hoti hain."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class Status(str, Enum):
    VERIFIED = "Verified"
    MANUAL_REVIEW = "Manual Review"
    NO_READ = "No Read"


@dataclass
class Detection:
    """Ek box: gaari ya plate."""
    label: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2) pixels
    track_id: int | None = None

    @property
    def center(self) -> tuple:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class PlateReading:
    text: str
    confidence: float


@dataclass
class Result:
    timestamp: str
    track_id: int | None
    plate_text: str
    confidence: float
    status: Status
    vehicle_class: str = ""
    plate_box: tuple = ()
    crop_file: str = ""
    seatbelt: str = ""          # "", "worn", "not_worn", "unknown"
    readings: list = field(default_factory=list)  # voting ke liye tamam readings

    def to_row(self) -> dict:
        row = asdict(self)
        row["status"] = self.status.value
        row["plate_box"] = ",".join(str(int(v)) for v in self.plate_box)
        row.pop("readings", None)
        row["confidence"] = round(float(self.confidence), 3)
        return row
