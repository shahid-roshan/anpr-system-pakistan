# ANPR System — Architecture, Planning, Design, Testing, Deployment, Maintenance

Author: Shahid Roshan
Stack: Python, FastAPI, OpenCV, YOLO (Ultralytics), PaddleOCR, BoT-SORT

## 1. Problem
CCTV camera sirf record karta hai. Humein chahiye ke camera khud:
gaari pehchane, number plate parhe, har gaari ka ek saaf record banaye,
aur shak wali reading ko alag rakhe taake banda check kar sakay.

## 2. Requirements
### Functional
- [x] Image, video file, webcam aur RTSP CCTV stream input
- [x] YOLO se vehicle detection (car, motorcycle, bus, truck)
- [x] YOLO se number plate detection (custom plate model)
- [x] Custom detection zone (polygon) — sirf zone ke andar reading
- [x] BoT-SORT tracking (Ultralytics) + IoU tracker fallback
- [x] PaddleOCR se plate reading, crop preprocessing ke saath
- [x] Kai frames ki readings par voting (best reading selection)
- [x] Result sorting: Verified / Manual Review / No Read
- [x] Live dashboard: video view, stats, results table, plate crops
- [x] CSV log download, har result ka crop save
- [x] Seatbelt violation module (optional model, plate se link)
- [x] CLI mode (bina dashboard ke video process karna)
### Non-functional
- [x] CPU par chale (chhota YOLO model, frame skipping)
- [x] Model na ho to system crash na ho (fallback detector, saaf error)
- [x] Har result ke saath confidence aur saboot (crop) ho
- [x] Config ek jagah (anpr/config.py), secrets code mein nahi

## 3. Architecture
```
Input (image / video / RTSP)
  -> Pipeline (anpr/pipeline.py)
       -> Detector (anpr/detector.py)   YOLO vehicle + YOLO plate
       -> Zone check (anpr/zone.py)     polygon ke andar hai ya nahi
       -> Tracker (anpr/tracker.py)     BoT-SORT / IoU, har gaari ki ID
       -> OCR (anpr/ocr.py)             PaddleOCR, crop saaf karke
       -> Sorting (anpr/sorting.py)     format + confidence -> status
       -> Storage (anpr/storage.py)     CSV + crops + JSON log
  -> FastAPI (app.py)  ->  Dashboard (static/index.html)
  -> CLI (anpr/cli.py)
```
Har module ka ek kaam hai. Model badalna ho to sirf detector.py / ocr.py
chhoona parta hai, baaki system waisa hi rehta hai.

## 4. Design decisions (kyun?)
- **Voting:** Ek frame ki OCR ghalti aam hai. Ek track ki kai readings mein
  jo sab se zyada baar aaye, wahi final. Is se accuracy asal mein barhti hai.
- **Manual Review alag:** System jhooti reading ko Verified nahi kehta.
  Shak ho to banda crop dekh kar confirm karta hai.
- **Zone:** Door ki chhoti plate par OCR fail hota hai aur ghalat data banta hai.
  Zone wahan rakho jahan plate bari aur saaf dikhti hai.
- **Fallbacks:** Plate model ya PaddleOCR na ho to bhi dashboard chalta hai,
  status No Read aata hai, crash nahi hota. Deployment mein ye bohat kaam aata hai.
- **Frame skipping:** CPU par har frame process karna zaroori nahi.
  Har 3rd frame kaafi hai, gaari zone mein kai frames rehti hai.

## 5. Data model (CSV columns)
timestamp, track_id, plate_text, confidence, status, vehicle_class,
plate_box, crop_file, seatbelt

## 6. Testing
- Unit tests: zone, sorting, plate format, voting, tracker, storage (`tests/`)
- API tests: health, image upload, logs, CSV download
- Manual test: sample image/video par annotated output dekhna
- Accuracy test: apne labeled test set par poori plate sahi parhne ki sharah
  ginna (ek harf ghalat = plate ghalat). Sirf dawa nahi, gin kar number.

## 7. Deployment
- Local: `run.sh` (Linux/Mac) ya `run.bat` (Windows), phir browser mein dashboard
- Docker: `Dockerfile` diya hai, `docker build -t anpr . && docker run -p 8000:8000 anpr`
- CCTV: dashboard mein RTSP URL do, ya CLI: `python -m anpr.cli --source rtsp://...`
- Models: `python scripts/download_models.py` (vehicle + plate model)

## 8. Maintenance
- Naya camera: sirf zone dobara set karo, code nahi badalna
- Accuracy kam ho: pehle Manual Review crops dekho, phir unhi images ko
  training data mein daal kar plate model dobara train karo
- Logs: data/logs/results.csv, crops: data/crops/ — purani files waqt par saaf karo
- Privacy: plate data hassas hai. Sirf ijazat wali footage use karo,
  CSV/crops har kisi ko mat do, retention policy rakho (maslan 30 din)

## 9. Roadmap
1. Pakistani plates par plate YOLO custom train
2. PaddleOCR custom train (plate crops par)
3. Seatbelt model train + violation dashboard
4. Red light / mobile use / overspeed modules
5. Angular frontend (FastAPI API pehle se ready hai)
