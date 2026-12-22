# Signa – Recognition & Continuous Milestone Architecture

This document defines Signa's decoupled architecture across three separate recognition milestones and details canonical training/inference parity.

---

## 1. Three Explicit Development Milestones (Scope Integrity)

| Milestone | Scope | Implementation Modules | Public Availability |
| :--- | :--- | :--- | :--- |
| **1. Isolated Sign Recognition** | Discrete hand gestures separated by rest or release cooldowns (`HELLO`, `YES`, `NO`, `THANK_YOU`, expandable vocabulary) | `backend/video_processor.py`, `backend/recognition.py`, `backend/text_output.py` | Active on Public `/` (**Sign Recognition**) |
| **2. Continuous Sign Segmentation & Gloss Sequence (Beta)** | Temporal motion-energy boundary detection + CTC-style repeat/blank collapse emitting timestamped **gloss sequences** (not grammatical English) | `backend/continuous_recognition.py` (`ContinuousSignSegmenter`, `ContinuousGlossDecoder`, `build_continuous_ctc_prototype`) | Private `/admin` -> **Continuous Sign Lab (Beta)** |
| **3. Grammatical ISL Sentence Translation** | Full continuous ISL syntax modeling (Topic-Comment ordering, non-manual markers, spatial verb agreement) | Planned research roadmap using sentence corpora (`ISL-CSLTR`, `iSign`) | Not claimed until trained & evaluated |

---

## 2. Live Runtime Recognition Pipeline (Public `/`)

```text
OpenCV Webcam (640x480, CAP_BUFFERSIZE=1)
   └─> Dedicated Background Thread (`RealtimeVideoProcessor`)
         ├─ Frame-skipped MediaPipe `HandLandmarker` (`landmark_stride=2`)
         ├─ Optional Pose/Face `MultimodalExtractor` (active ONLY if `feature_mode == "multimodal"`)
         ├─ Canonical Wrist/Scale/Inter-Hand Normalization -> `SequenceBuffer` (O(1) per-frame cache)
         ├─ Frame-skipped `@tf.function` Classifier Inference (`inference_stride=3`)
         ├─ `PredictionSmoother` (rolling probability average, window=5)
         └─ `TextOutputManager` (confidence >= 0.75, 3 consecutive checks, release/cooldown guard)
```

### Canonical Feature Parity (`backend/preprocessing.py` & `backend/multimodal_features.py`)

Both training (`backend/prepare_dataset.py`) and live inference (`backend/recognition.py`) read the same `FeatureSchema` dimensions stored in `label_map.json`:
1. **`single_hand` (63-D):** Wrist `(lm[0])` subtracted, divided by `max_i ||lm[i] - lm[0]||`.
2. **`two_hands` (126-D):** Left (`63-D`) + Right (`63-D`); 1-hand inputs map cleanly to Right slot `[63:126]` while Left remains zeros.
3. **`two_hands_rel` (136-D):** `two_hands` (`126-D`) + `10-D` inter-hand spatial relation geometry (L/R active flags, wrist displacement vector `dx, dy, dz`, wrist distance, palm-centroid distance, index-tip distance, vertical elevation delta, span ratio).
4. **`multimodal` (176-D):** `two_hands_rel` (`136-D`) + `24-D` upper-body Pose (8 upper-body joints relative to mid-shoulder origin & shoulder width) + `16-D` Face expression/head cues (inter-ocular normalized mouth aperture, brow heights, eye openness, and yaw/pitch/roll proxies). Missing hands or optional modalities zero-pad safely without crashing.

---

## 3. Continuous Sign Segmentation (`backend/continuous_recognition.py`)

1. **`compute_frame_motion_energy`:** Measures L2 velocity across normalized coordinates between adjacent frames.
2. **`ContinuousSignSegmenter`:** Uses dual hysteresis thresholds (`motion_start_threshold=0.022`, `motion_idle_threshold=0.012`), minimum/maximum segment bounds (`12–55` frames), and pause/hand-drop boundary detection (`pause_gap_frames=6`).
3. **`ContinuousGlossDecoder`:** Resamples each segmented gesture window to `expected_seq_len`, scores via `SignRecognizer`, filters low-confidence blanks, and collapses repeats cleanly via `collapse_gloss_stream()` to emit chronological `GlossToken` objects and compute Levenshtein gloss **Word Error Rate (WER)**.
