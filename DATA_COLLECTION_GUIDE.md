# Signa – Data Collection & Vocabulary Expansion Guide (Phases 3 & 6)

This guide explains how to collect high-quality, multi-session Indian Sign Language (ISL) gesture sequences for Signa using either the **private `/admin` Data Collection studio** or the **command-line collector**, and how to inspect, back up, and verify dataset quality without data leakage.

---

## 1. Preserving the Core 4 Signs & Expanding Vocabulary

Signa currently ships with a verified 4-sign production baseline (`HELLO`, `YES`, `NO`, `THANK_YOU`) and a structured **12-category ISL catalog** (`ISL_CATEGORIES` and `ISL_GESTURE_CATALOG` in `backend/config.py`) covering **43 verified starter signs**:

1. **Greetings:** `HELLO`, `NAMASTE`, `WELCOME`, `BYE`
2. **Common Responses:** `YES`, `NO`, `THANK_YOU`, `PLEASE`, `SORRY`
3. **Everyday Communication:** `HELP`, `I_ME`, `YOU`, `NAME`, `STOP`
4. **Family and Relationships:** `FAMILY`, `FRIEND`, `MOTHER`, `FATHER`
5. **Food and Drinks:** `WATER`, `FOOD`, `HOME`
6. **Education:** `SCHOOL`, `BOOK`, `TEACHER`
7. **Numbers:** `ONE`, `TWO`, `THREE`, `FIVE`
8. **Time and Dates:** `TODAY`, `TOMORROW`, `TIME`
9. **Directions:** `LEFT`, `RIGHT`
10. **Emotions:** `GOOD`, `BAD`, `HAPPY`
11. **Common Questions:** `WHAT`, `WHERE`, `MORE`
12. **Common Actions:** `COME`, `GO`, `WAIT`, `WORK`

> **Strict Verification Policy:** Only add signs whose meaning and execution match an authentic reference (such as ISLRTC or INCLUDE). Do not invent gestures or assign arbitrary meanings.

---

## 2. Recording Requirements for Generalization (Preventing Split Leakage)

To make trained models work across **different users, cameras, rooms, and lighting**:

1. **Multi-Session & Multi-Signer Diversity:** Collect at least **20–30 sequences per class** across **at least 3 distinct recording sessions / signers**. Signa's `prepare_dataset.py` automatically enforces `session_grouped` splitting (never putting clips from the same `signer::session_id` in both `train` and `test`) once all qualifying classes reach `>= 3` distinct sessions.
2. **Variation Dimensions Recorded in Sidecar `.json`:**
   - `signer`: Participant identifier (`signer_01`, `signer_02`, ...)
   - `lighting`: `normal`, `bright`, `low_light`, `side_lit`
   - `background`: `standard`, `plain_wall`, `cluttered`, `outdoor`
   - `signing_speed`: `slow`, `normal`, `fast`
   - `camera_distance`: `close`, `medium`, `far`
   - `handedness`: `right`, `left`, `both`
   - `sign_type`: `static` or `dynamic`
3. **One-Hand vs. Two-Hand vs. Multimodal:**
   - Use `--hands 2` for two-hand signs (`NAMASTE`, `HELP`, `FRIEND`, `FAMILY`, `HOME`, `SCHOOL`, `BOOK`, `WORK`, `STOP`, `WAIT`, `TIME`, `WHAT`, `MORE`, `HAPPY`).
   - Enable `capture_multimodal` in `/admin` when signs rely on face/body proximity (`PLEASE`, `SORRY`, `WATER`, `FOOD`, `MOTHER`, `FATHER`, `THANK_YOU`, `WHAT`, `WHERE`), storing companion `*_mm.npz` upper-body Pose (24-D) and Face expression/head orientation (16-D) features alongside `.npy` hand landmarks.

---

## 3. Method A: Collect via Private `/admin` Studio (Recommended)

1. Navigate to `http://localhost:8501/admin` and sign in with your configured admin password.
2. Switch workspace mode at the top to **ML Training & ISL Admin Centre**.
3. Open the **Data Collection** tab:
   - Choose a target sign from **Verified ISL Catalog** (reviews verified meaning, handedness, and non-manual notes automatically) or enter a verified custom label.
   - Configure **Hand Capture** (`1` or `2`), **Samples/Burst**, **Signer ID**, **Lighting**, **Background**, **Signing Speed**, **Camera Distance**, and optional Pose+Face multimodal toggle.
   - Click **Start Collector Camera**, click **Record Sample Burst**, perform each sign clearly, and click **Stop Camera** when finished.
4. Switch to the **Vocabulary & Dataset** tab to:
   - Visually inspect any recorded sample using **Preview Landmark Filmstrip**.
   - Delete bad or mistimed recordings (`Delete Selected Sample`) instead of duplicating clips.
   - Export compressed `.zip` dataset backups (`Export Dataset Backup (.zip)`).

---

## 4. Method B: Collect & Manage via Command Line (`backend.collect_data` & `backend.dataset_tools`)

```powershell
# Activate virtual environment
venv\Scripts\activate

# Collect 15 one-hand dynamic samples for THANK_YOU from signer_02 under bright lighting
python -m backend.collect_data --label THANK_YOU --hands 1 --samples 15 --signer signer_02 --lighting bright --speed normal

# Collect 15 two-hand samples for NAMASTE (static/hold)
python -m backend.collect_data --label NAMASTE --hands 2 --samples 15 --sign-type static --signer signer_02

# Audit dataset quality, session counts, and leakage readiness
python -m backend.dataset_tools audit

# Record immutable SHA-256 dataset snapshot
python -m backend.dataset_tools snapshot

# Export compressed ZIP dataset backup under dataset/backups/
python -m backend.dataset_tools backup

# Extract landmarks from locally downloaded licensed videos (e.g., INCLUDE-50)
python -m backend.dataset_tools import-videos --input-dir D:\Downloads\INCLUDE50 --hands 2 --source INCLUDE50_local --max-per-class 25

# Extract landmarks from locally downloaded licensed static sign images
python -m backend.dataset_tools import-images --input-dir D:\Downloads\Static_ISL --hands 2 --source Static_ISL_local
```

Inside the OpenCV collector window: press **`SPACE`** to start/pause recording and **`Q`** or **`ESC`** to exit cleanly and release webcam hardware.
