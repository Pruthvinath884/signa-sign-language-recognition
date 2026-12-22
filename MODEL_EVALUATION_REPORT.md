# Signa – Model Evaluation & Regression Report (Phase 8)

All evaluation results reported below were measured strictly on **unseen held-out test splits** using Scikit-learn and compiled TensorFlow CPU execution (`model/saved_model/stage_comparison.json` & `stages/stage2_static_realsign62/static_evaluation_metrics.json`).

---

## 1. Multi-Stage Model Comparison

| Stage | Model / Branch | Real Classes | Schema (Dims) | Splits (`Train / Val / Test`) | Best Val Acc | Held-Out Test Acc | Macro F1 | CPU Inference Latency | Params |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original Baseline** (`v_20261216_181245`) | Dynamic GRU | `4` | `single_hand` (`63`) | `34 / 8 / 11` | `100.00%` | `100.00%` | `1.0000` | `14.81 ms` | `~70K` |
| **Stage 1** (`v_20261222_135021_stage1_core4`) | Dynamic GRU (+`_NONE_`) | `4` | `two_hands_rel` (`136`) | `34 / 18 / 11` | `61.11%` | `100.00%` | `1.0000` | `8.86 ms` | `144,149` |
| **Stage 2 (`RealSign62` Static Full)** | Static MLP (+`_NONE_`) | `26` | `two_hands_rel` (`136`) | `30,616 / 2,697 / 4,079` | **`99.15%`** | **`91.59%`** (`90.54%` mirrored) | **`0.9239`** | **`0.662 ms`** | `48,875` |
| **Stage 3 (`stage3_common`)** | Dynamic GRU (+`_NONE_`) | `28` | `two_hands_rel` (`136`) | `375 / 71 / 110` | `90.14%` | `80.00%` | `0.7626` | `2.372 ms` | `145,709` |
| **Stage 4 (`stage4_full52` — Deployed)** | BiGRU + GRU (+`_NONE_`) | `57` | `two_hands_rel` (`136`) | `758 / 125 / 218` | **`88.00%`** | **`85.32%`** | **`0.8246`** | **`3.863 ms`** | `233,514` |
| **Stage 4 Pose Ablation (`stage4_full52_pose`)** | Multimodal GRU (+`_NONE_`) | `57` | `Hands + Pose` (`160`) | `758 / 125 / 218` | **`98.40%`** | **`94.04%`** | **`0.9071`** | `2.919 ms` | `156,858` |

> **Engineering Updates (ISLRTC 2-Hand Parity + Full `RealSign62` Symmetry + Open Daily Words):**
> - Fixed `frontend/public_site.py` (`feature_mode` check) so live web webcam tracking runs in **2-hand mode (`max_num_hands=2`)** for all 20 two-handed ISLRTC alphabets and two-handed dynamic words, and tightened `HandDetector` overlapping-hand thresholds (`0.48 / 0.42 / 0.42`).
> - Upgraded Stage 2 Static MLP using all `RealSign62` (`CC0-1.0`) training photos with **bilateral Left/Right horizontal mirror symmetry** (`30,616` train samples) plus `_NONE_` reject (`non_alphabet_reject_rate = 97.14%`, `false_reject_rate = 3.68%`), resolving opposite-hand `0/10` misses on `C, D, I, L, O, U, V` (`90.54%` mirrored unseen accuracy across `4,079` test photos).
> - Added `5` verified `CC BY 4.0` `INCLUDE` daily-living classes (`FRIEND`, `HOSPITAL`, `MARKET`, `OKAY`, `SCHOOL`) into Stage 4 (`57` classes, `false_reject_rate = 1.38%`, `reject_specificity = 88.89%`) with ambidextrous 1-hand symmetry for `HELLO, YES, NO, OKAY, GOOD, QUIET, HAT`.

---

## 2. Core 4 Signs & Native Verification Inside Deployed 57-Class Model

- **Held-out Stage 4 Test Subset (`218` unseen clips):**
  - `HELLO`: Precision `1.0000` | Recall `0.6667` | F1 **`0.8000`** (`support=12`)
  - `YES`: Precision `1.0000` | Recall `1.0000` | F1 **`1.0000`** (`support=4`)
  - `NO`: Precision `1.0000` | Recall `1.0000` | F1 **`1.0000`** (`support=1`)
  - `THANK_YOU`: Precision `0.7778` | Recall `1.0000` | F1 **`0.8750`** (`support=7`)
  - New `CC BY 4.0` daily words sample: `HOSPITAL` (`F1=1.0000`), `OKAY` (`F1=1.0000`), `MARKET` (`F1=0.6667`), `SCHOOL` (`F1=0.6667`), `FRIEND` (`F1=0.0000`, `support=3` — needs Pose/more samples).
- **All 53 Native Signa Webcam Clips Scored via Deployed Dual-Branch `SignRecognizer` (Right + Mirrored Left):**
  - `HELLO`: **`23 / 23` Right** | **`23 / 23` Left**
  - `YES`: **`20 / 20` Right** | **`20 / 20` Left**
  - `NO`: **`4 / 4` Right** | **`4 / 4` Left**
  - `THANK_YOU`: **`6 / 6` Right**

---

## 3. Underperforming Signs & Data Improvement Priorities

- **Dynamic 57-Class GRU (`stage4_full52`):**
  - Classes with `0` or `1` test clips (`BIRD`, `DRY`, `HOUSE`, `NO`, `PRIEST`, `WHITE`): collect additional multi-session recordings (`>= 20` per sign).
  - Lower F1 hand-only confusions (`support >= 2`): `FRIEND` (`F1=0.0000`, `support=3`), `GIRL` (`F1=0.4000`, `support=2`), `FAN` (`F1=0.5000`, `support=3`), `BOY` (`F1=0.5714`, `support=4`), `GOOD` (`0.6000`), `QUIET` (`0.6000`), `YEAR` (`0.6000`), `BLACK`, `GOOD_MORNING`, `MARKET`, `SCHOOL` (`0.6667`). Adding `Pose` landmarks lifts `57`-class test accuracy to **`94.04%`**.
- **Static 26-Class `RealSign62` (`stage2_static_realsign62`, `4,079` unseen test images):**
  - `24 / 26` letters scored `>= 0.75` F1; **`Z`** (`F1=0.5638`, `support=135`) and **`Q`** (`F1=0.7033`, `support=148`) need additional multi-signer depth separation to avoid overlap with `_NONE_` / pinched fingers.

---

## 4. Measured Live Pipeline Benchmark (`utils/benchmark.py`, Promoted 57-Class GRU)

Measured on workstation CPU (`640×480`, `60` frames, `v_20261222_141525_stage4_full52`):

| Metric | Baseline Unoptimized (`stride=1`, `.predict()`, no cache) | Optimized Signa Pipeline (`stride=2/2`, `SequenceBuffer`, `@tf.function`) | Speedup / Gain |
| :--- | :---: | :---: | :---: |
| **Effective FPS** | `13.84 FPS` | **`66.53 FPS`** | **`4.81×` faster** |
| **Avg Frame Latency** | `72.25 ms` | **`15.03 ms`** | **`79.2%` reduction** |
| **P95 Frame Latency** | `104.33 ms` | **`29.96 ms`** | **`71.3%` reduction** |
| **Model Step Inference** | `83.87 ms` | **`4.56 ms`** | **`18.4×` faster** |
| **RSS Memory / CPU %** | `540.4 MB` / `125.8%` | `541.0 MB` / `123.0%` | Stable RSS (`+0.6 MB`) |
