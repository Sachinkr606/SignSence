# SignSence

Real-time hand gesture recognition for **45 gestures** (1-hand and 2-hand) built with **MediaPipe HandLandmarker**, a **Residual Landmark MLP (TFLite)**, and a **Hand-Cropped MobileNetV2 CNN (TFLite)** served through a single Flask app ready for **Render**.

## Project Structure

- `app.py` — Flask web server (`gunicorn app:app` / `python app.py`) and optional local OpenCV webcam mode (`--webcam`). Includes feature extraction, hand filtering, 1-hand/2-hand gesture masking, and adaptive hybrid fusion.
- `templates/index.html` — Browser UI with live webcam streaming, mirror toggle, overlaid hand skeletons, top-3 smoothed predictions, and image upload fallback.
- `requirements.txt` — Unified dependency list (uses `tensorflow-cpu` and `opencv-python-headless` on Linux/Render).
- `render.yaml` — Render deployment blueprint.
- `train.ipynb` — Leak-free subject-split training pipeline for both the Landmark MLP and MobileNetV2 CNN, with `.tflite` and `class_names.json` export.
- `models/` — Runtime model artifacts:
  - `signsence_landmarks.tflite` (270 KB)
  - `signsence_mobilenetv2.tflite` (2.6 MB)
  - `class_names.json` (45 class labels)
  - `hand_landmarker.task` (auto-downloaded on startup if missing)
- `all_45_gestures_collage.jpg` — Labeled 9×5 visual reference of all 45 gesture classes.

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open **`http://127.0.0.1:8000`** in your browser and click **Start Camera** (or **Upload Image**).

> **Camera access note:** Browsers only allow webcam access on `http://127.0.0.1`, `http://localhost`, or `https://` URLs.

### Optional Local OpenCV Window

`opencv-python-headless` does not include GUI windows. To run the desktop OpenCV window locally, install `opencv-python` and run:

```powershell
python app.py --webcam --mirror
```

## Deploy to Render

1. **Commit the compact runtime models** (`.gitignore` ignores `*.tflite` by default):
   ```powershell
   git add -f models/signsence_landmarks.tflite models/signsence_mobilenetv2.tflite models/class_names.json
   git commit -m "Add runtime TFLite models"
   git push
   ```
   `hand_landmarker.task` is downloaded automatically by `app.py` on startup if it is not committed.
2. **Create a service on Render**:
   - Connect your GitHub repository as a **Blueprint** (uses `render.yaml` automatically), or create a **Web Service** with:
     - **Build Command:** `pip install -r requirements.txt`
     - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120`
     - **Health Check Path:** `/health`
     - **Environment Variables:**
       - `PYTHON_VERSION=3.12.10`
       - `TF_CPP_MIN_LOG_LEVEL=2`
       - `TF_ENABLE_ONEDNN_OPTS=0`
3. Render serves your app over **HTTPS**, so browser webcam access works out of the box.

## API Endpoints

- `GET /` — Web interface.
- `GET /health` — Service health check (`status`, `loaded`, `mode`, `classes`).
- `POST /api/predict?threshold=0.45` — Accepts a multipart form upload under field `image` and returns JSON with `label`, `confidence`, `uncertain`, `hands_detected`, `mode`, `top3`, `landmarks`, `crop_box`, and `latency_ms`. Returns `hands_detected: 0` and `label: null` when no hand is detected.

## Training

Open and run `train.ipynb` to retrain the models with leak-free subject-wise splits (`s01`–`s08` train, `s09` validation, `s10` test) and export updated `.keras`, `.tflite`, and `class_names.json` files to `models/`.
