# Live Demo

Watch it here: https://shahid-roshan.github.io/anpr-system-pakistan/

The demo page embeds a real-traffic demo video: vehicle detection,
tracking, plate detection and OCR running on real footage. Plates far
from the camera read partially and are sorted into Manual Review
instead of fake Verified results — that honesty is part of the design.

Run the full system locally:

```bash
pip install -r requirements.txt
python scripts/download_models.py
uvicorn app:app --port 8765
```

Then open http://127.0.0.1:8765
