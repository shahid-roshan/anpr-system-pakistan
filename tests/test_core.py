"""Unit tests: zone, sorting, voting, tracker, storage, API."""
import cv2
import numpy as np
from fastapi.testclient import TestClient

from anpr.models import Detection, PlateReading, Result, Status
from anpr.sorting import classify, clean_plate_text, extract_plate, is_valid_plate_format, vote
from anpr.storage import Storage
from anpr.tracker import IoUTracker, iou
from anpr.zone import Zone


def test_zone_contains():
    zone = Zone([(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)])
    assert zone.contains((500, 500), 1000, 1000)
    assert not zone.contains((50, 50), 1000, 1000)


def test_plate_format():
    assert is_valid_plate_format("ABC-1234")
    assert is_valid_plate_format("LEA-123")
    assert not is_valid_plate_format("HELLO")
    assert clean_plate_text(" abc 1234 ") == "ABC-1234"


def test_sorting():
    assert classify("ABC-1234", 0.95) is Status.VERIFIED
    assert classify("ABC-1234", 0.70) is Status.MANUAL_REVIEW
    assert classify("XYZ", 0.95) is Status.MANUAL_REVIEW   # format shak wala
    assert classify("", 0.0) is Status.NO_READ
    assert classify("ABC-1234", 0.30) is Status.NO_READ


def test_voting():
    readings = [PlateReading("ABC-1234", 0.9), PlateReading("ABC-1234", 0.8),
                PlateReading("ABC-1239", 0.99)]
    best = vote(readings)
    assert best.text == "ABC-1234"
    assert vote([]).text == ""


def test_tracker_keeps_id():
    tracker = IoUTracker()
    a = tracker.update([Detection("car", 0.9, (0, 0, 100, 100))])[0]
    b = tracker.update([Detection("car", 0.9, (5, 5, 105, 105))])[0]
    c = tracker.update([Detection("car", 0.9, (500, 500, 600, 600))])[0]
    assert a.track_id == b.track_id != c.track_id
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_storage_csv_and_crop(tmp_path, monkeypatch):
    from anpr import config
    monkeypatch.setattr(config.settings, "crops_dir", tmp_path / "crops")
    monkeypatch.setattr(config.settings, "logs_dir", tmp_path / "logs")
    storage = Storage()
    result = Result("2026-12-30 15:00:00", 1, "ABC-1234", 0.95, Status.VERIFIED)
    crop = np.full((40, 160, 3), 255, np.uint8)
    storage.add(result, crop)
    assert result.crop_file.endswith(".jpg")
    assert "ABC-1234" in storage.csv_path.read_text()
    assert storage.stats()["Verified"] == 1


def test_api_health_and_image():
    from app import app
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200 and health.json()["ok"]
    frame = np.full((480, 640, 3), 120, np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    res = client.post("/api/process-image",
                      files={"file": ("test.jpg", buf.tobytes(), "image/jpeg")})
    assert res.status_code == 200
    assert "results" in res.json() and "annotated_image" in res.json()


def test_extract_plate_ignores_city():
    assert extract_plate("ISLAMABAD-QN-868") == "QN-868"
    assert extract_plate("LAHORE ABC-1234") == "ABC-1234"
