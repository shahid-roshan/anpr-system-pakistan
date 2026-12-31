"""FastAPI backend + live dashboard.

Run:  uvicorn app:app --host 0.0.0.0 --port 8000
Phir browser mein http://localhost:8000 kholo.
"""
from __future__ import annotations

import base64
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from anpr.config import BASE_DIR, settings
from anpr.pipeline import Pipeline

app = FastAPI(title="ANPR System", version="1.0.0")
pipeline = Pipeline()

settings.ensure_dirs()
app.mount("/crops", StaticFiles(directory=settings.crops_dir), name="crops")


def _result_json(r) -> dict:
    row = r.to_row()
    row["crop_url"] = f"/crops/{r.crop_file}" if r.crop_file else ""
    return row


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"ok": True, "system": pipeline.status(), "stats": pipeline.storage.stats()}


@app.post("/api/process-image")
async def process_image(file: UploadFile = File(...)):
    data = await file.read()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Image parhi nahi gayi")
    annotated, results = pipeline.process_image(frame)
    ok, buf = cv2.imencode(".jpg", annotated)
    return {
        "annotated_image": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
        "results": [_result_json(r) for r in results],
        "stats": pipeline.storage.stats(),
    }


@app.post("/api/process-video")
async def process_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        results = pipeline.process_video(path)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    finally:
        Path(path).unlink(missing_ok=True)
    return {"results": [_result_json(r) for r in results],
            "stats": pipeline.storage.stats()}


class ZoneUpdate(BaseModel):
    points: list[list[float]]


@app.post("/api/zone")
def update_zone(zone: ZoneUpdate):
    from anpr.zone import Zone
    try:
        pipeline.zone = Zone([tuple(p) for p in zone.points])
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True, "points": zone.points}


@app.get("/api/logs")
def logs():
    return {"results": [_result_json(r) for r in reversed(pipeline.storage.results)],
            "stats": pipeline.storage.stats()}


@app.get("/api/logs.csv")
def logs_csv():
    if not pipeline.storage.csv_path.exists():
        raise HTTPException(404, "Abhi koi log nahi")
    return FileResponse(pipeline.storage.csv_path, media_type="text/csv",
                        filename="anpr_results.csv")


@app.get("/api/stream")
def stream(source: str):
    """Live MJPEG: RTSP CCTV URL ya video file path do.
    Dashboard mein <img src="/api/stream?source=rtsp://...">"""
    src = int(source) if source.isdigit() else source

    def frames():
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            return
        index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
                if index % settings.frame_skip:
                    continue
                annotated, frame_results = pipeline.process_frame(frame)
                for result, crop, _v, _p in frame_results:
                    if result.status.value == "Verified":
                        pipeline.storage.add(result, crop)
                ok, buf = cv2.imencode(".jpg", annotated)
                if ok:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                           + buf.tobytes() + b"\r\n")
        finally:
            cap.release()

    return StreamingResponse(frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")
