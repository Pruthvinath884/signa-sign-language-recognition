# Signa – Project Audit & Verified ISL Dataset Guide

This document covers **Phase 1 (System Audit)** and **Phase 2 (Verified Indian Sign Language Dataset Research & Collection Strategy)** for the Signa ISL Recognition platform.

---

## Part 1: Existing Project Audit Report (Phase 1)

### 1.1 Existing Architecture & Working Components

| Area | Implemented Files | Verified Status |
| :--- | :--- | :--- |
| **Application Router** | `app.py` | Clean `st.navigation(..., position="hidden")` routing between public website (`/`) and private `/admin` editor. |
| **Public Website** | `frontend/public_site.py`, `frontend/visuals.py`, `frontend/styles.css` | Complete public UI (`Home`, `Sign Recognition`, `About Signa`, `Help / FAQ`). Exposes zero ML internals, training controls, or dataset counts. |
| **Private Admin Auth & Editor** | `backend/admin_auth.py`, `backend/site_content.py`, `frontend/admin_editor.py` | Fail-closed PBKDF2-SHA256 authentication (`/admin`) guarding live frontend customization controls with draft/publish/reset persistence. |
| **Webcam Capture** | `backend/camera.py` | `WebcamManager` using `CAP_DSHOW`/`CAP_MSMF`/`CAP_ANY` at `640×480` with `CAP_PROP_BUFFERSIZE=1`, 24 warm-up reads, stall/blank-frame checks, and multi-session ownership locking. |
| **Real-Time Threading** | `backend/video_processor.py` | `RealtimeVideoProcessor` background daemon (`~29.5 FPS` verified) decouples OpenCV/MediaPipe/TF inference from Streamlit UI reruns and streams inline JPEG data URIs cleanly. |
| **Hand Landmark Extraction** | `backend/hand_detection.py` | `HandDetector` built on `mediapipe==1.5.0` (`HandLandmarker` Tasks API using `model/hand_landmarker.task`), deterministic Left/Right slot assignment `(2, 21, 3)`, thread-safe `RLock`, and startup warm-up. |
| **Canonical Preprocessing** | `backend/preprocessing.py` | Wrist-relative + scale-invariant normalization for single-hand `(63,)` and two-hand `(126,)` vectors, sequence length resampling, and $O(1)$ incremental `SequenceBuffer` caching. |
| **Model & Inference** | `model/gru_model.py`, `backend/recognition.py`, `backend/text_output.py` | Stacked regularized GRU (`96 -> 48 -> Dense 48 -> Softmax`), compiled `@tf.function` fixed-signature inference, `PredictionSmoother`, duplicate-word release/cooldown prevention, and word + timestamp history. |
| **Training & Versioning** | `backend/collect_data.py`, `backend/prepare_dataset.py`, `model/train.py`, `backend/model_manager.py`, `utils/evaluation.py` | Working 4-class baseline trained (`v_20261216_181245`), Scikit-learn reports + PNG plots, and snapshot backups under `model/saved_model/versions/`. |

### 1.2 Observed Baseline Dataset & Model Reality Check

Inspection of `d:\SlrsMpP\dataset\collected` and `d:\SlrsMpP\model\saved_model` prior to expansion revealed:

- **Classes & Sample Counts (53 real sequences total, all `(30, 21, 3)`):**
  - `HELLO`: **23** sequences across 2 recording sessions (`s20261216_162437`: 20, `s20261216_175844`: 3)
  - `YES`: **20** sequences across 1 recording session (`s20261216_162921`: 20)
  - `THANK_YOU`: **6** sequences across 1 recording session (`s20261216_175844`: 6)
  - `NO`: **4** sequences across 1 recording session (`s20261216_175844`: 4)
  - Existing sidecar `.json` metadata recorded `session_id` without `signer` identifiers (`signer=None`).
- **Active Production Model (`v_20261216_181245`, backed up to `model/saved_model/backups/baseline_4class_v_20261216_181245/`):**
  - Input schema: `single_hand` `(30, 63)` (`SEQUENCE_LENGTH=30`, `NUM_FEATURES=63`).
  - Split counts: `34` train / `8` validation / `11` test (`split_strategy: "stratified_random"`).
  - Recorded `test_accuracy: 1.0` across 11 held-out samples (`HELLO`: 5, `NO`: 1, `THANK_YOU`: 1, `YES`: 4).
  - **Honest Assessment:** Because every class currently has only 1–2 recording sessions (`< 3` distinct sessions/signers per class), `prepare_dataset.py` had to fall back from `session_grouped` to `stratified_random`. Therefore, high baseline accuracy reflects single-signer/single-session performance rather than multi-signer generalization, and `NO` (4 samples) / `THANK_YOU` (6 samples) are underrepresented.

### 1.3 Identified Gaps & Planned Modular Upgrades (Phases 2–13)

| Gap Identified | Planned Upgrade & Target Modules |
| :--- | :--- |
| Hand-only feature pipeline (`63` / `126` dims); no inter-hand relational geometry, pose, facial expression, or static pooling | Add `backend/multimodal_features.py` with `two_hands_rel` (136-D), MediaPipe Tasks Pose + Face extractors (`multimodal`, 176-D), missing-modality masking, and static feature pooling. |
| Single sequence architecture (`gru`) only; no static classifier, TCN, LSTM, or training-only augmentation | Add `model/sequence_models.py` (`GRU`, `LSTM`, `TCN`, `BiGRU-Attention`, `Static MLP`) + safe training-split-only augmentation and fair multi-model comparison in `model/train.py`. |
| New training immediately overwrites active `model/saved_model/` without staging/approval | Add candidate vs. approved model promotion, hot-reload signal, and rollback controls in `backend/model_manager.py`. |
| Starter 28-item catalog missing full 12-category ISL metadata & static/dynamic/non-manual tags | Expand `ISL_CATEGORIES` (all 12 categories) & `ISL_GESTURE_CATALOG` in `backend/config.py`. |
| Missing dataset integrity auditing, sample waveform/keypoint preview, `.zip` backup export, and licensed external video/image ingestion | Add `backend/dataset_tools.py` and enhance `backend/collect_data.py` & `backend/prepare_dataset.py`. |
| No isolated continuous sign segmentation prototype or real CPU/FPS before-vs-after benchmark suite | Add `backend/continuous_recognition.py` (Phase 7 milestone) and `utils/benchmark.py` (Phase 9). |
| No private authenticated UI for training, collection, evaluation charts, benchmarks, and model governance | Integrate `frontend/admin_ml_centre.py` strictly inside the authenticated `/admin` route (`frontend/admin_editor.py`), leaving `/` completely unchanged for public visitors. |

---

## Part 2: Verified Authentic Indian Sign Language (ISL) Datasets (Phase 2)

> **Compliance Rule:** Never treat generic ASL/BSL hand-gesture datasets as Indian Sign Language (ISL), never scrape copyrighted videos, and never fabricate synthetic datasets as real human signing data. Verify license terms on each repository page before redistribution or commercial deployment.

### 2.1 Publicly Accessible ISL Dataset & Reference Matrix

| Dataset / Resource | Publisher & Source URL / ID | License & Permitted Usage | Signs / Classes | Samples & Format | Hand & Feature Scope | Known Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **INCLUDE** *(IIT Madras / AI4Bharat)* | Zenodo Record **`4010759`** (`https://zenodo.org/record/4010759`) & GitHub **`AI4Bharat/INCLUDE`** | **CC BY 4.0** *(Attribution 4.0 International — research & commercial allowed with attribution to Sridhar et al.)* | **263** word classes across **15 categories** | ~**4,287–4,292 videos** (~0.27M frames), predefined `train.csv` / `test.csv`, recorded with deaf students in natural conditions | Dynamic **1-hand & 2-hand** isolated word videos (`.mov` / `.mp4`) + face/body visible | Full archive is multi-GB; natural lighting/background variation; requires landmark extraction for lightweight laptop training |
| **INCLUDE-50** *(Benchmark Subset)* | Subset index inside Zenodo **`4010759`** & `AI4Bharat/INCLUDE` | **CC BY 4.0** | **50** selected word classes across major categories | ~**958 videos** (~766 train / 192 test) | Dynamic **1-hand & 2-hand** isolated word videos | Intended for rapid benchmarking and tuning rather than full-vocabulary coverage |
| **ISL-CSLTR** *(Continuous Sign Language)* | **Mendeley Data** & Kaggle (`ISL-CSLTR: Indian Sign Language Dataset`) | Open research dataset (check Mendeley card; **CC BY / CC BY-NC** academic/non-commercial terms typically apply) | **100** spoken-language sentences (+ word-level frames) | **700** annotated videos, **18,863** sentence-level frames, **1,036** word images by **7 signers** | Continuous **2-hand + body + face** video sentences | Only 7 signers and 100 fixed sentences; insufficient alone for open-domain grammatical ISL translation |
| **CISLR** *(Corpus for ISL Recognition)* | Hugging Face **`Exploration-Lab/CISLR`** (`dataset.csv`, `prototype.csv`, `test.csv`) | **AFL-3.0** *(Academic Free License v3.0 per Hugging Face dataset card)* | ~**4,700** word classes | Word-level video corpus + prototype evaluation splits | Word-level **1-hand & 2-hand** videos | Designed around low-shot/prototype benchmarks; heterogeneous external clips |
| **iSign** *(IIT Bombay / Exploration-Lab)* | Hugging Face **`Exploration-Lab/iSign`** | **CC BY-NC-SA 4.0** *(Non-Commercial, ShareAlike — research only)* | Large continuous sentence / phrase benchmark | **118,000+** video-sentence / pose pairs | Continuous video & extracted pose/keypoint sequences | **Non-commercial license**; cannot be shipped in commercial proprietary products without separate permission |
| **ISLRTC Official Lexicon** | **Indian Sign Language Research and Training Centre** (`https://islrtc.nic.in`) & official DIKSHA/YouTube channels | Government of India / ISLRTC copyright — **free for educational reference & hyperlinking; commercial redistribution or bulk repackaging prohibited without written consent** | **10,000+** standardized ISL dictionary terms | Curated educational reference videos & *Sign Learn* app entries | Official **1-hand, 2-hand & non-manual** reference demonstrations | Not distributed as an open ML training archive for bulk scraping; use **only for verified sign meaning & handshape reference** unless formal permission is obtained |
| **Static ISL Alphabets & Digits** | Academic GitHub/Kaggle releases (e.g., `RealSign62`, `DeepKothadiya/Static_ISL`, Kaggle ISL A–Z sets) | Varies per repo (**MIT / Apache-2.0 / CC BY / CC BY-NC** — verify per dataset card before use) | Static **A–Z** (26) and/or **0–9** (10) | Thousands of static RGB frames (often ~700–1,000/class) | Mostly **static fingerspelling** (many ISL letters are two-handed, e.g., B, D, G, H, K, M, N, P, Q, R, S, X, Z) | **Cannot model dynamic movement signs**; background/lighting overfitting is common in single-background static image datasets |

### 2.2 Recommended Acquisition & Import Strategy for Signa

1. **Maintain a Strict Clean Core First:** Keep Signa's manually collected native webcam sequences (`HELLO`, `YES`, `NO`, `THANK_YOU`) in `dataset/collected/` and expand each to **>= 25–30 sequences across >= 3 distinct recording sessions / >= 2 signers** so splits graduate from `stratified_random` to genuine `session_grouped` evaluation.
2. **Adopt Legally Clear External Data Offline (Zero Scraping):**
   - For **dynamic isolated ISL words** (20–50+ vocabulary scale), download **INCLUDE-50** or **INCLUDE** directly from **Zenodo Record `4010759`** (`CC BY 4.0`).
   - Run Signa's offline landmark importer (`python -m backend.dataset_tools import-video-dir ...`) on your local download folder to extract MediaPipe 21-landmark sequences (and optional pose/face cues) into `dataset/collected/<LABEL>/` with verified provenance (`signer` / `source` tags in `.json` sidecars) so original videos stay untouched and training remains lightweight on laptop CPU.
   - For **static two-handed ISL alphabet/numbers**, verify an MIT/CC-BY static dataset license first, inspect visually to confirm Indian Sign Language (NOT American Sign Language, which is mostly one-handed!), and ingest via `python -m backend.dataset_tools import-image-dir ...`.
   - Keep **ISLRTC** strictly as a human **visual reference oracle** when verifying how to sign any new ISL catalog entry before webcam recording.
   - Reserve **ISL-CSLTR** / **iSign** strictly for the **Phase 7 Continuous Recognition** research milestone, honoring `CC BY-NC-SA 4.0` non-commercial restrictions on `iSign`.
