# Signa – Indian Sign Language Recognition Platform

**Breaking Communication Barriers.**  
*Communicate beyond words with AI-powered sign recognition.*

Signa is a standalone, browser-accessible computer vision platform that recognizes selected Indian Sign Language (ISL) dynamic gestures and ISLRTC static fingerspelling (`A–Z`) through a standard webcam and converts them into readable, stabilized text in real time.

> **Scope Note:** Public Signa performs **isolated sign and alphabet recognition** across its trained vocabulary (`82` unique active ISL classes). Continuous gloss segmentation (`backend/continuous_recognition.py`) is an internal Beta module, and complete grammatical ISL sentence translation is not claimed.

---

## Main Features

- **Public Accessibility Website (`/`):**
  - **Home:** Clear overview and direct entry into live recognition.
  - **Sign Recognition:** Real-time webcam preview with natural selfie mirroring while running unmirrored MediaPipe tracking under the hood for accurate anatomical Left/Right handedness; displays the active running word, timestamped gestured word list, and accumulated paragraph output with duplicate-word suppression, top1–top2 margin filtering, and release cooldown controls.
  - **About Signa & Help / FAQ:** Non-technical product overview, supported sign guidance, and camera troubleshooting.
- **Dual-Branch Real-Time Recognition Engine:**
  - **Dynamic Sequence Branch:** TensorFlow/Keras Bidirectional GRU + GRU classifier supporting `57` dynamic ISL words (`HELLO`, `YES`, `NO`, `THANK_YOU`, `OKAY`, `HOSPITAL`, `MARKET`, `SCHOOL`, `GOOD_MORNING`, etc.) plus a `_NONE_` non-sign rejection class (`85.32%` unseen test accuracy on `218` held-out clips; `4.56 ms` compiled CPU step inference).
  - **Static Fingerspelling Branch:** Lightweight `136-D` landmark MLP supporting `26` ISL alphabets (`A–Z` trained on `RealSign62 CC0-1.0` with bilateral Left/Right mirror symmetry) plus a `_NONE_` non-alphabet rejection class (`91.59%` raw / `90.54%` opposite-hand unseen test accuracy across `4,079` photos; `0.662 ms` inference; `97.14%` non-alphabet reject rate).
  - **Threaded Non-Blocking Streaming:** Dedicated background thread (`backend/video_processor.py`) delivering `66.53 FPS` benchmarked processing (`4.81×` faster than unoptimized baseline).
- **Private Authenticated Studio (`/admin`):**
  - Protected server-side via PBKDF2-SHA256 authentication (`backend/admin_auth.py`), featuring live Website Customization (`frontend/admin_editor.py`) and the Dataset Collection, Multi-Stage GRU Training, Model Evaluation & Rollback Centre (`frontend/admin_ml_centre.py`).

---

## Technologies Used

- **Frontend:** Streamlit (`>=1.40.0`), custom CSS (`frontend/styles.css`), responsive HTML components
- **Backend & Computer Vision:** Python 3.10+, OpenCV (`opencv-python`), MediaPipe Tasks (`HandLandmarker`, optional `PoseLandmarker`/`FaceLandmarker`), NumPy
- **Machine Learning & Evaluation:** TensorFlow / Keras (Dual-Branch BiGRU/GRU + Static MLP), Scikit-learn, Pandas, Matplotlib
- **Audio & Utilities:** `pyttsx3` (optional offline TTS), `psutil` (CPU/RSS telemetry), `requests`

---

## Project Structure

```text
.
├── app.py                              # Main Streamlit entry point and `/` vs `/admin` router
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes venv, raw datasets, backups, and secrets
├── .streamlit/
│   └── config.toml                     # Light theme and headless Streamlit server settings
├── config/
│   └── site_published.json             # Published public site copy and design tokens
├── frontend/
│   ├── styles.css                      # Bright SaaS CSS theme
│   ├── public_site.py                  # Public website pages (Home, Sign Recognition, About, FAQ)
│   ├── admin_editor.py                 # Authenticated visual site editor (/admin)
│   └── admin_ml_centre.py              # Private ISL dataset, training & model governance UI
├── backend/
│   ├── config.py                       # Canonical paths, catalog & stability/threshold defaults
│   ├── camera.py                       # Thread-safe OpenCV capture with blank-frame checks
│   ├── hand_detection.py               # MediaPipe 21-point 1-hand/2-hand landmark detector
│   ├── preprocessing.py                # 136-D/160-D normalization & incremental SequenceBuffer
│   ├── recognition.py                  # Compiled TensorFlow Dual-Branch inference & smoother
│   ├── text_output.py                  # Confidence/margin gating, cooldown & history manager
│   ├── video_processor.py              # Background capture + MediaPipe + inference threads
│   ├── multimodal_features.py          # Inter-hand geometry, pose & facial feature helpers
│   ├── continuous_recognition.py       # Beta temporal sign boundary & gloss decoder
│   ├── collect_data.py                 # Sequence recorder CLI & storage helpers
│   ├── prepare_dataset.py              # Validation, normalization & session-grouped splitting
│   ├── dataset_downloader.py           # Resumable, license-verified open ISL downloader
│   ├── isl_data_pipeline.py            # Dynamic sequence + RealSign62 static extractor
│   ├── vocabulary_inventory.py         # Documented vs downloaded vs trained sign tracker
│   ├── model_manager.py                # Model versioning, backup-first promotion & rollback
│   ├── site_content.py                 # Sanitized JSON config & uploaded asset handler
│   └── admin_auth.py                   # PBKDF2-SHA256 admin credential verification
├── model/
│   ├── gru_model.py                    # Baseline GRU architecture
│   ├── dual_branch_model.py            # Dual-Branch Dynamic BiGRU/GRU + Static MLP builders
│   ├── sequence_models.py              # Temporal CNN/BiGRU experimentation helpers
│   ├── train.py                        # Standalone baseline training script
│   ├── train_isl_stages.py             # Multi-stage ISL + Static A-Z training pipeline
│   └── saved_model/                    # Promoted active `.keras` models, label maps & metrics
├── dataset/
│   └── collected/                      # Core native gesture sequences (HELLO, YES, NO, THANK_YOU)
├── data/
│   └── metadata/                       # Dataset manifests, licenses & vocabulary inventory JSONs
├── notebooks/
│   └── experimentation.ipynb           # Experimentation and dataset analysis notebook
└── utils/
    ├── evaluation.py                   # Scikit-learn metrics, confusion matrices & curves
    └── benchmark.py                    # Live FPS, latency, CPU & RSS profiler
```

---

## Installation Instructions

```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/signa-sign-language-recognition.git
cd signa-sign-language-recognition

# 2. Create and activate a Python virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# Or macOS / Linux:
# python3 -m venv venv && source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **First-Run Asset Note:** MediaPipe's `hand_landmarker.task` (~7.5 MB) is ignored from Git and automatically downloaded to `model/hand_landmarker.task` on first startup by `backend/hand_detection.py`.

---

## Configuration Requirements

- **Public App (`/`):** Works immediately out of the box using the promoted models in `model/saved_model/` and theme settings in `.streamlit/config.toml` (light mode, `headless = true`).
- **Private Studio (`/admin`):** Requires a server-side admin credential before login is enabled. Generate and store a salted `PBKDF2-SHA256` hash locally via:

  ```powershell
  python -m backend.admin_auth --set-password
  ```

  Or configure environment variables (do **not** commit credentials):
  - `SIGNA_ADMIN_PASSWORD_HASH` (recommended: `pbkdf2_sha256$...`)
  - `SIGNA_ADMIN_PASSWORD` (plaintext fallback for local testing only)
- **Optional Dataset Expansion:** To download verified open ISL corpora (`INCLUDE-50`, `INCLUDE CC BY 4.0` daily words, `RealSign62 CC0-1.0`) and retrain all stages, see [MODEL_TRAINING_GUIDE.md](MODEL_TRAINING_GUIDE.md) and [DATASET_DOWNLOAD_GUIDE.md](DATASET_DOWNLOAD_GUIDE.md).

---

## How to Run Locally

```powershell
streamlit run app.py
```

- Public Signa UI: `http://localhost:8501`
- Private Admin Studio: `http://localhost:8501/?route=admin` *(or `http://localhost:8501/admin`)*

### Optional Benchmark & Evaluation Checks

```powershell
python -m utils.benchmark
python -m model.train_isl_stages --run-stage4-only
```

---

## Deployment Instructions

1. **Local / Workstation / On-Premise Server (Hardware Webcam Mode):**
   - When running locally (`http://localhost:8501`), `backend.camera.detect_camera_backend_mode()` selects OpenCV `WebcamManager` (`cv2.VideoCapture`) on the host. Ensure OS camera privacy permissions allow Python/terminal camera access and no other process locks camera index `0`.
   - Launch with `streamlit run app.py --server.port 8501 --server.headless true`.
2. **Streamlit Community Cloud (Recommended Public HTTPS Hosting):**
   - Push `main` branch (`app.py` entry point) with `requirements.txt`, `packages.txt` (`libgl1`, `libegl1`, `libgles2`, `libglib2.0-0`, `libsm6`, `libxext6`, `libxrender1`), and `.streamlit/config.toml` (`enableCORS = true`, `enableXsrfProtection = true`).
   - Connect your GitHub repository (`Pruthvinath884/signa-sign-language-recognition`), branch `main`, main file `app.py` on **Streamlit Community Cloud** (supports automatic redeploy on pushes to `main`).
   - On headless cloud hosts, Signa automatically switches `Sign Recognition` to its built-in browser camera bridge (`frontend/webcam_bridge` over HTTPS/WSS, zero TURN setup required) so remote visitors grant browser camera permissions directly over HTTPS (`SIGNA_CAMERA_MODE=auto|browser|local|webrtc`).
   - Optional environment variables / Streamlit **Secrets** (`Settings -> Secrets`, never commit `.streamlit/secrets.toml` or `.env`):
     - `SIGNA_ADMIN_PASSWORD_HASH` — Required to enable the private `/admin` studio (`pbkdf2_sha256$...` generated by `python -m backend.admin_auth --set-password`).
     - `SIGNA_CAMERA_MODE` — Optional (`auto`, `browser`, `local`, or `webrtc`; defaults to `auto`).
     - `SIGNA_ICE_SERVERS_JSON` — Optional JSON list of custom WebRTC STUN/TURN servers (when `SIGNA_CAMERA_MODE=webrtc`).
     - `GOOGLE_TRANSLATE_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `AZURE_TRANSLATOR_KEY` — Optional backend keys for English-to-Kannada paragraph translation (falls back automatically to standard HTTPS translation when unset; never exposed to the frontend).

---

## Additional Documentation

- [MODEL_TRAINING_GUIDE.md](MODEL_TRAINING_GUIDE.md) — End-to-end sample collection, preparation, and GRU training walkthrough
- [MODEL_EVALUATION_REPORT.md](MODEL_EVALUATION_REPORT.md) — Stage 1–4 unseen test metrics, Core-4 checks & latency comparison
- [ISL_VOCABULARY_INVENTORY.md](ISL_VOCABULARY_INVENTORY.md) — Honest funnel tracking documented vs. downloaded vs. trained classes
- [ONLINE_DATASET_SOURCES.md](ONLINE_DATASET_SOURCES.md) & [DATASET_LICENSES.md](DATASET_LICENSES.md) — Online dataset URLs, licensing audit & attribution rules
- [PERFORMANCE_OPTIMIZATION.md](PERFORMANCE_OPTIMIZATION.md) & [CONTINUOUS_RECOGNITION_ROADMAP.md](CONTINUOUS_RECOGNITION_ROADMAP.md)
