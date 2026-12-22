# Signa – Data Preprocessing & Canonical Feature Guide (Phases 4 & 6)

Signa enforces **strict mathematical parity** between offline dataset preparation (`backend/prepare_dataset.py`, `backend/isl_data_pipeline.py`) and live webcam inference (`backend/preprocessing.py`, `backend/recognition.py`).

---

## 1. Separation of Static Image Branch vs. Dynamic GRU Sequences

- **Dynamic Sequence Data (`INCLUDE-50` + Signa Webcam Clips):** Real temporal videos/recordings with frame-to-frame motion are resampled via linear interpolation to fixed window length `T = 30` frames and fed into TensorFlow/Keras **GRU** sequence classifiers (`(30, F)`).
- **Static Image Data (`RealSign62` A–Z ISL Alphabets):** Individual photographs represent stationary postures and **are NEVER duplicated across 30 frames to simulate fake movement videos**. Static images are extracted cleanly into single normalized `(F,)` landmark vectors and routed to Signa's dedicated **Static Classification Branch (`static_sign_model.keras`)**.
- **Variant Compatibility Rule:** Before combining datasets sharing a category name, Signa audits handedness distributions (`1-Hand` vs `2-Hand`). For example, `ayesha_isl_alpha` showed `0/52` two-hand detections and `38/52` undetected crops during inspection and was **excluded** from contaminating `RealSign62`'s verified 2-hand ISL fingerspelling branch.

---

## 2. Coordinate Normalization & Feature Schemas

| Feature Schema | Dim | Mathematical Definition | Real-Time Compatibility |
| :--- | :---: | :--- | :--- |
| **`single_hand`** | `63` | 21 `(x, y, z)` keypoints minus wrist `lm[0]`, scaled by `max_i ||lm[i] - lm[0]||` | `1-Hand` baseline |
| **`two_hands`** | `126` | Left Hand (`63`) + Right Hand (`63`) wrist/scale normalized independently (`[63:126]` populated when 1-hand promoted) | `1-Hand` & `2-Hand` |
| **`two_hands_rel`** | `136` | `two_hands` (`126`) + `10-D` inter-hand spatial relation geometry: `[left_active, right_active, wrist_dx/scale, wrist_dy/scale, wrist_dz/scale, wrist_dist, palm_dist, index_tip_dist, elev_delta, span_ratio]` | **Primary Expanded Schema** (`1-Hand`, `2-Hand` & `Static`) |
| **`multimodal_pose`** | `160` | `two_hands_rel` (`136`) + `24-D` upper-body Pose (`[0, 7, 11, 12, 13, 14, 15, 16]` mid-shoulder normalized) | `INCLUDE-50` Pose ablation & full-body capture |
| **`multimodal`** | `176` | `two_hands_rel` (`136`) + Pose (`24`) + Face non-manual cues (`16`) | Opt-in holistic research |

### Cross-Dataset Coordinate Equivalence (`INCLUDE-50` -> Signa Webcam)

`INCLUDE-50` Holistic sequences store coordinates centered at the shoulder midpoint and scaled isotropically by inter-shoulder distance. Subtracting wrist `p_0` and dividing by `max_i ||p_i - p_0||` cancels out any frame-global translation `c` and uniform positive scale `s`:
$$\frac{(p_i - c)/s - (p_0 - c)/s}{\max_j \|(p_j - c)/s - (p_0 - c)/s\|} = \frac{p_i - p_0}{\max_j \|p_j - p_0\|}$$
yielding exact invariance between offline `INCLUDE-50` landmark clips and live webcam MediaPipe `HandLandmarker` output.

---

## 3. Data Preparation Commands

```powershell
# Prepare dynamic multi-stage splits & static RealSign62 landmarks programmatically
python -c "from backend.isl_data_pipeline import prepare_dynamic_isl_dataset, extract_realsign62_static_landmarks; print(prepare_dynamic_isl_dataset('stage4_full52')); print(extract_realsign62_static_landmarks())"

# Or prepare custom Signa webcam dataset under dataset/collected/
python -m backend.prepare_dataset --feature-mode two_hands_rel
```
