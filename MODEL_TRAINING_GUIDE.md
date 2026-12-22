# Signa – Multi-Architecture Model Training & Governance Guide (Phases 4, 5, 11)

This guide explains how to prepare canonical datasets, train and fairly compare multiple deep learning & static ISL models, apply training-only augmentation safely, and approve or roll back production models without disrupting live Signa users.

---

## 1. Feature Schemas (`backend/config.py` & `backend/preprocessing.py`)

Training and real-time inference execute the **exact same normalization math**:

| Schema Key | Dimensions | Description | Best For |
| :--- | :--- | :--- | :--- |
| `single_hand` | `63` | 21 `(x, y, z)` landmarks centered at wrist & scaled by max wrist-to-joint distance | Lightweight 1-hand signs (`HELLO`, `YES`, `NO`, `THANK_YOU`) |
| `two_hands` | `126` | Left hand (`63`) + Right hand (`63`), zero-padded for absent hands | Mixed 1-hand & 2-hand vocabularies (`NAMASTE`, `HELP`, `BOOK`) |
| `two_hands_rel` | `136` | `two_hands` (`126`) + `10` inter-hand spatial relation features (wrist vector/distance, palm distance, fingertip distance, L/R active flags) | Two-hand interactive signs (`STOP`, `TIME`, `FRIEND`, `WORK`) |
| `multimodal` | `176` | `two_hands_rel` (`136`) + upper-body Pose (`24`, mid-shoulder normalized) + Face non-manual cues (`16`, inter-ocular normalized) | Face/body-anchored & grammatical signs (`THANK_YOU`, `WATER`, `MOTHER`, `WHAT`) |

---

## 2. Supported Classifier Architectures (`model/sequence_models.py`)

| Architecture Flag | Description | Notes |
| :--- | :--- | :--- |
| `gru` | `LayerNorm -> GRU(96) -> GRU(48) -> Dense(48) -> Softmax` | Default sequence classifier for dynamic gestures |
| `tcn` | Dilated `Conv1D(64)` + `BatchNorm` + dual GlobalAvg/Max pooling | Lowest CPU sequence latency; very fast training & inference |
| `lstm` | `LayerNorm -> LSTM(96) -> LSTM(48) -> Dense(48) -> Softmax` | Long-range recurrent sequence baseline |
| `bigru` | `Bidirectional(GRU(56))` + dual temporal pooling + `Dense(64)` | Bidirectional context for complex dynamic 2-hand/multimodal signs |
| `static_mlp` | Dual pooled `(Mean, Max)` frame summary + `Dense(96 -> 48)` | Fast lightweight classifier for static postures & fingerspelling |

---

## 3. Data Splitting, Leakage Guard & Safe Augmentation (`backend/prepare_dataset.py`)

1. **Session/Signer-Grouped Splitting:** When every qualifying class has `>= 3` distinct `label::signer::session_id` groups, `prepare_and_save_dataset()` places entire recording sessions cleanly into either `train`, `validation`, or `test`. When classes have fewer than 3 sessions, it records `"split_strategy": "stratified_random"` honestly so reviewers know cross-session generalization has not yet been tested.
2. **Training-Split-Only Augmentation (`--augment`):** Applies mild Gaussian jitter (`std=0.012`), isotropic scaling (`0.94–1.06`), and temporal speed warping (`0.88–1.12`) **strictly to `X_train` after splitting**. Validation and test sets (`X_val`, `X_test`) remain untouched real recordings.

---

## 4. Command-Line Training & Comparison

### Step A — Prepare Splits Independently (Optional Inspect First)

```powershell
python -m backend.prepare_dataset --feature-mode auto --min-samples 4
```

Output artifacts are saved under `dataset/processed/`:
- `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy`
- `label_encoder.json`, `dataset_summary.json`, `test_metadata.json`

### Step B — Train a Single Candidate Model (Safe Staging Recommended)

```powershell
# Stage as candidate inside model/saved_model/versions/<version_id>/ without overwriting active model
python -m model.train --architecture gru --feature-mode auto --epochs 40 --batch-size 16 --augment --stage-only

# Train TCN (fast 1D-CNN) and promote immediately after automatic pre-promote backup
python -m model.train --architecture tcn --feature-mode auto --epochs 40 --augment
```

### Step C — Fair Multi-Architecture Comparison on Identical Splits

```powershell
python -m model.train --compare --epochs 25 --augment --stage-only
```

Reads one deterministic split, trains `GRU`, `TCN`, `LSTM`, and `Static MLP` sequentially as candidate versions (never clobbering `model/saved_model/`), measures held-out accuracy, macro F1, parameter count, size KB, and compiled inference latency, and saves `model/saved_model/model_comparison.json`.

---

## 5. Governed Model Approval, Hot-Reload & Rollback (`backend/model_manager.py`)

In `/admin` -> **ML Training & ISL Admin Centre**:
1. Review trained **Candidate** versions under **Evaluation & Benchmarks** and **Versions & Approval**.
2. Click **Approve & Promote to Production (Hot-Reload Live Site)** to:
   - Automatically archive & back up the active model (`model/saved_model/backups/pre_promote_<timestamp>/`).
   - Copy approved artifacts into `model/saved_model/`.
   - Immediately reload `SignRecognizer` on `/` without restarting Streamlit (`sync_with_disk()` / `refresh_model_state()`).
3. Click **Approve & Promote** on any prior `archived` version at any time to perform an instant **1-click rollback**.

CLI version check & rollback helper:

```powershell
python -c "import json; from backend.model_manager import list_model_versions; print(json.dumps(list_model_versions(), indent=2))"
```
