"""CLI: python -m anpr.cli --source video.mp4
       python -m anpr.cli --source rtsp://camera/stream
       python -m anpr.cli --source photo.jpg --out annotated.jpg"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .pipeline import Pipeline

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="ANPR — CCTV number plate reader")
    parser.add_argument("--source", required=True, help="image, video, webcam number ya RTSP URL")
    parser.add_argument("--out", help="annotated image/video yahan save karo")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    pipeline = Pipeline()
    print("System status:", json.dumps(pipeline.status()))

    source = int(args.source) if args.source.isdigit() else args.source
    if isinstance(source, str) and Path(source).suffix.lower() in IMAGE_SUFFIXES:
        frame = cv2.imread(source)
        if frame is None:
            raise SystemExit(f"Image parhi nahi gayi: {source}")
        annotated, results = pipeline.process_image(frame)
        if args.out:
            cv2.imwrite(args.out, annotated)
            print("Annotated image:", args.out)
    else:
        writer = None

        def on_frame(annotated):
            nonlocal writer
            if args.out:
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(
                        args.out, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                writer.write(annotated)

        results = pipeline.process_video(source, max_frames=args.max_frames,
                                         on_frame=on_frame)
        if writer:
            writer.release()
            print("Annotated video:", args.out)

    for r in results:
        print(f"[{r.status.value}] track={r.track_id} plate={r.plate_text or '-'} "
              f"conf={r.confidence:.2f} crop={r.crop_file}")
    print("Stats:", pipeline.storage.stats())
    print("CSV:", pipeline.storage.csv_path)


if __name__ == "__main__":
    main()
