"""Test ke liye synthetic CCTV sample banao (gaari + plate ABC-1234).
Asal test apni asal photo/video par karna."""
import cv2
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "samples"
OUT.mkdir(exist_ok=True)


def frame(car_x: int) -> np.ndarray:
    img = np.full((720, 1280, 3), (70, 70, 70), np.uint8)       # road
    cv2.rectangle(img, (0, 0), (1280, 180), (140, 120, 90), -1)  # background
    cv2.line(img, (0, 620), (1280, 620), (255, 255, 255), 4)
    # gaari
    cv2.rectangle(img, (car_x, 300), (car_x + 460, 600), (30, 30, 160), -1)
    cv2.rectangle(img, (car_x + 70, 210), (car_x + 390, 320), (30, 30, 160), -1)
    cv2.rectangle(img, (car_x + 90, 230), (car_x + 370, 310), (200, 220, 240), -1)
    for cx in (car_x + 90, car_x + 370):
        cv2.circle(img, (cx, 600), 52, (20, 20, 20), -1)
        cv2.circle(img, (cx, 600), 24, (180, 180, 180), -1)
    # plate
    cv2.rectangle(img, (car_x + 130, 470), (car_x + 330, 540), (255, 255, 255), -1)
    cv2.rectangle(img, (car_x + 130, 470), (car_x + 330, 540), (0, 0, 0), 3)
    cv2.putText(img, "ABC-1234", (car_x + 142, 522),
                cv2.FONT_HERSHEY_SIMPLEX, 1.35, (0, 0, 0), 4)
    return img


if __name__ == "__main__":
    cv2.imwrite(str(OUT / "sample_car.jpg"), frame(410))
    writer = cv2.VideoWriter(str(OUT / "sample_cctv.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), 15, (1280, 720))
    for i in range(90):
        writer.write(frame(80 + i * 9))
    writer.release()
    print("Sample ready:", OUT)
