# Signa – Scalable GRU & Dual-Branch Training Guide (Phase 5)

This guide covers multi-stage TensorFlow/Keras GRU training (`model/train_isl_stages.py`, `model/dual_branch_model.py`) across verified dynamic and static ISL datasets.

---

## 1. Architecture Overview (`model/dual_branch_model.py`)

Signa uses TensorFlow/Keras with two distinct, honest branches:

1. **Dynamic Sequence GRU Classifier (`build_dynamic_gru_classifier`):**
   - Input `(30, F)` where `F=136` (`two_hands_rel`) or `F=160` (`two_hands_rel + pose`).
   - `LayerNormalization -> GRU(128, return_sequences=True, dropout=0.25) -> GRU(64, return_sequences=False, dropout=0.25) -> Dense(64, relu) -> Dropout(0.30) -> Dense(num_classes, softmax)`.
   - Trained with `Adam`, `sparse_categorical_crossentropy`, bounded inverse-frequency `class_weight`, `EarlyStopping(patience=10, restore_best_weights=True)`, `ModelCheckpoint`, `ReduceLROnPlateau`, and training-split-only jitter/time-warp augmentation.

2. **Static Fingerspelling Classifier (`build_static_landmark_classifier`):**
   - Input `(136,)` single-frame normalized landmarks (`RealSign62` A–Z).
   - `LayerNormalization -> Dense(192, relu) -> BatchNorm -> Dropout(0.25) -> Dense(96, relu) -> BatchNorm -> Dropout(0.30) -> Dense(26, softmax)`.
   - **Strict Integrity:** Never synthesizes fake 30-frame motion videos from single images.

---

## 2. Five-Stage Training Execution

| Stage | Scope | Feature Dim | Purpose |
| :--- | :--- | :---: | :--- |
| **Stage 1** (`stage1_core4`) | `HELLO`, `YES`, `NO`, `THANK_YOU` (`53` clips) | `136` | Verify parity of core 4 baseline signs |
| **Stage 2** (`stage2_static_realsign62`) | 26 ISL A–Z alphabets (`RealSign62`, `CC0-1.0`) | `136` | Dedicated static fingerspelling classifier branch |
| **Stage 3** (`stage3_common`) | `23` everyday ISL dynamic words (`444` clips) | `136` | Intermediate everyday vocabulary expansion |
| **Stage 4** (`stage4_full52`) | `52` dynamic ISL words (`INCLUDE-50` + Core 4, `978` clips) | `136` | Primary expanded dynamic vocabulary model |
| **Stage 4 Ablation** (`stage4_full52_pose`) | Same `52` dynamic words with `24-D` upper-body Pose | `160` | Quantifies posture contribution (`+7.54%` unseen test accuracy gain) |
| **Stage 5** (Evaluation & Promotion Gate) | Compare stages, check Core-4 F1, back up active model, promote on pass | `136` | Safe non-destructive deployment |

---

## 3. Exact Execution Commands

```powershell
venv\Scripts\activate

# Execute Dynamic GRU Stages (1, 3, 4 + Pose ablation) cleanly into model/saved_model/stages/
python -m model.train_isl_stages --run-dynamic --epochs-dynamic 55

# Execute Stage 2 Static Alphabet Classifier extraction & training (RealSign62)
python -m model.train_isl_stages --run-static --epochs-static 40

# Execute full staged pipeline + conditional promotion gate (backs up prior model first!)
python -m model.train_isl_stages --promote-if-passes
```
