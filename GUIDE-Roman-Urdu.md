# ANPR System — Roman Urdu Guide
## Shahid ke liye: CCTV se Number Plate parhne wala AI system

Ye guide usi system jaisa hai jo post mein tha:
CCTV camera -> gaari detect -> number plate detect -> plate parhna (OCR)
-> gaari ko track karna -> dashboard par result + CSV log + plate ki photo (crop)

---

## 1. Us ne kya kya use kiya?

### YOLO — Gaari aur Plate dhoondna
- YOLO ek object detection model hai. Ye har video frame mein batata hai:
  "gaari yahan hai, plate yahan hai" (box bana kar).
- Gaari ke liye ready-made (COCO par trained) YOLO chal jata hai,
  kyunke us mein car, truck, bus, motorcycle pehle se hain.
- Plate ke liye YOLO ko khud train karna parta hai, kyunke ready-made
  model mein "number plate" class nahi hoti.
- Chhota model (YOLOv8n / YOLO11n) CPU par bhi chal jata hai,
  bara model (s/m) zyada accurate lekin slow hota hai.

### PaddleOCR — Plate parhna
- Plate ka box milne ke baad us hisse ko kaat (crop) kar OCR ko dete hain.
- OCR plate par likhe harf aur number parhta hai, maslan `ABC-1234`.
- Us ne "custom-trained" PaddleOCR use kiya, matlab apni plate images
  par OCR ko train kiya taake us ke camera/plates par accuracy barhe.
- OCR se pehle crop ko saaf karna parta hai: bara karna (upscale),
  grayscale, contrast theek karna. Ye step accuracy mein bohat farq dalta hai.

### BoT-SORT — Gaari ko Track karna
- Video mein ek hi gaari 100 frames mein aati hai.
  Tracking har gaari ko ek ID deta hai, taake:
  - Ek gaari ka result sirf ek dafa save ho (duplicate na ho).
  - Sab se saaf frame ki plate parhi jaye (best frame selection).
  - Baad mein seatbelt violation usi gaari/plate se jor sakain.
- Ultralytics (YOLO wali library) mein BoT-SORT ready-made milta hai:
  `model.track(source, tracker="botsort.yaml")`

### Detection Zone — Sirf ek hisse mein parhna
- Camera view par ek polygon (chaar konay wala area) bana dete hain.
- Sirf us zone ke andar wali gaariyon ki plate parhi jati hai.
- Faida: door wali, chhoti ya aadhi dikhne wali plates par
  ghalat reading nahi hoti, system fast bhi rehta hai.

### Dashboard + CSV Logs + Plate Crops
- Live dashboard: video, boxes, aur side par results ki list.
- Har result ke saath plate ki chhoti photo (crop) save hoti hai,
  taake banda khud check kar sakay ke reading sahi thi ya nahi.
- CSV file mein har entry: time, plate number, confidence, status, crop ka naam.
- Tumhare stack ke hisaab se: backend **Python + FastAPI**,
  frontend **Angular** (ya shuru mein simple HTML page).

### Smart Result Sorting
- **Verified:** OCR confidence zyada (maslan 85%+) aur plate ka format sahi.
- **Manual Review:** Kuch parha gaya lekin confidence kam hai,
  banda crop dekh kar confirm kare.
- **No Read:** Plate mili lekin parhi nahi gayi
  (blur, andhera, angle, ya plate bohat chhoti).
- Ye sorting hi asal smart cheez hai: system jhooti reading ko
  "sahi" keh kar save nahi karta.

---

## 2. Poora flow (pipeline)

```
CCTV / Video (RTSP ya MP4)
        |
        v
Har frame lo (OpenCV)
        |
        v
YOLO: gaari + plate detect karo
        |
        v
Plate zone ke andar hai? -- nahi --> chhor do
        | haan
        v
BoT-SORT: gaari ki ID (track)
        |
        v
Plate crop kaato -> saaf karo -> PaddleOCR se parho
        |
        v
Kai frames ki readings mila kar best reading chuno (voting)
        |
        v
Verified / Manual Review / No Read mein rakho
        |
        v
Dashboard par dikhao + CSV mein likho + crop save karo
```

---

## 3. Tum kis order mein banao (step by step)

### Phase 1 — Sirf ek photo par (sab se pehle ye)
1. Python install karo, phir:
   ```
   pip install ultralytics opencv-python paddleocr
   ```
2. Ek gaari ki photo lo, YOLO se gaari detect karo.
3. Plate ke liye pehle ready-made plate model dhoondo (Roboflow Universe
   par license plate models milte hain) ya khud train karo (Phase 4).
4. Plate crop par PaddleOCR chala kar number parho.
5. **Goal:** ek photo do, plate number print ho. Bas.

### Phase 2 — Video + Tracking
1. MP4 video par frame by frame wahi kaam karo.
2. `model.track(..., tracker="botsort.yaml")` se har gaari ko ID do.
3. Ek gaari ki kai readings mein se sab se zyada baar aane wali
   reading ko final rakho (voting). Is se ek frame ki ghalti khatam ho jati hai.

### Phase 3 — Zone + CSV + Dashboard
1. Frame par polygon zone banao, sirf zone wali plates parho.
2. Har final result CSV mein likho aur plate crop save karo.
3. FastAPI se backend banao:
   - Video upload / RTSP URL lene ki API
   - Results ki API
   - CSV download ki API
4. Angular (ya simple HTML) dashboard: live view + results table
   + Verified / Manual Review / No Read ke rang.

### Phase 4 — Apna model train karna (Pakistani plates)
1. Data jama karo: plate wali gaariyon ki photos.
   - Roboflow Universe / Kaggle par license plate datasets hain.
   - Apni photos bhi lo (din, raat, barish, mukhtalif angle).
   - **Note:** dusron ki CCTV footage sirf ijazat se use karna.
2. Roboflow par plate ke gird box bana kar label karo.
3. Data ko train / validation / test mein banto (70/20/10).
4. YOLO train karo:
   ```
   yolo detect train data=data.yaml model=yolo11n.pt epochs=100 imgsz=640
   ```
5. PaddleOCR ko apni plate crops par train karo
   (ye thora mushkil step hai; pehle ready-made OCR se kaam chalao,
   jab system chal jaye tab custom training karo).
6. Accuracy aise napo: kitni plates bilkul sahi parhi gayin
   (poori plate sahi = sahi, ek harf ghalat = ghalat).
   Sirf "90%" kehna kaafi nahi, test data par gin kar batao.

### Phase 5 — Seatbelt violation (us ka next step)
1. Seatbelt ke liye alag YOLO model train karo
   (driver ke seenay par belt hai ya nahi).
2. Violation mile to usi track ID se gaari ki plate jor do.
3. Dashboard par: plate + violation + photo saboot ke tor par.
4. Isi tarah baad mein: mobile use, red light, overspeed (do cameras se).

---

## 4. Folder structure (aisa rakho)

```
anpr-system/
  backend/
    main.py          <- FastAPI app
    detector.py      <- YOLO (gaari + plate)
    ocr.py           <- PaddleOCR
    tracker.py       <- BoT-SORT settings
    zone.py          <- detection zone check
    sorting.py       <- Verified / Manual / No Read
  frontend/          <- Angular dashboard
  models/
    plate_yolo.pt    <- tumhara trained plate model
  data/
    crops/           <- plate ki photos
    logs/results.csv
  samples/           <- test video / photos
  requirements.txt
```

## 5. Aam maslay (pehle se pata hon to time bachta hai)
- **Plate chhoti hai:** camera door hai to OCR fail hoga. Zone wahan rakho
  jahan plate bari dikhti hai.
- **Raat / IR camera:** plate safed chamakti hai, reading mushkil hoti hai.
  Raat ka data training mein lazmi shamil karo.
- **Pakistani plates:** upar Urdu text aur neeche sheher ka naam bhi hota hai.
  OCR ko sirf bare harf/number parhne par train/focus karo,
  aur format check rakho (maslan 2-3 harf + 3-4 number).
- **Blur:** tez gaari ki plate dhundli hoti hai. Voting (kai frames)
  is ka sab se acha hal hai.
- **Duplicate results:** tracking ID ke baghair ek gaari 50 dafa save hogi.
  BoT-SORT isiliye hai.
- **CPU slow hai:** chhota YOLO model (n) use karo, har frame ki bajaye
  har dusra/teesra frame process karo.

## 6. Tumhe kya seekhna hoga (isi order mein)
1. Python + OpenCV basics (frame, crop, box draw karna)
2. Ultralytics YOLO chalana, phir apna model train karna
3. PaddleOCR chalana, crop saaf karna
4. Tracking ka concept (BoT-SORT ready-made use karna kaafi hai)
5. FastAPI backend + Angular dashboard (ye tumhe pehle se aata hai)
6. Dataset banana aur label karna (Roboflow)

---
**Pehla chhota goal:** Ek photo par plate detect + number print.
Ye ho jaye to baaki sab is ke upar banta hai.
