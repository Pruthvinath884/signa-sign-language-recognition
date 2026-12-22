# Signa – Continuous Sign Language Recognition Roadmap (Phase 7)

Signa separates **Isolated Sign Recognition**, **Continuous Gloss Segmentation**, and **Full Grammatical ISL Translation** as three explicit milestones so public claims stay scientifically accurate.

---

## 1. Milestone Comparison

| Stage | Objective | Current Implementation | Status |
| :--- | :--- | :--- | :--- |
| **Milestone 1: Isolated Sign Recognition** | Classify discrete signs cleanly with stability filtering & anti-duplicate release cooldown | `RealtimeVideoProcessor` + `SignRecognizer` (GRU + Static branch) + `TextOutputManager` | **Production Active (`/`)** |
| **Milestone 2: Continuous Sign Segmentation & Gloss Decoding** | Detect motion boundaries inside uninterrupted streams, segment intervals, collapse repeats, and emit chronological gloss sequences + WER | `ContinuousSignSegmenter`, `ContinuousGlossDecoder`, `collapse_gloss_stream`, `compute_gloss_word_error_rate` (`backend/continuous_recognition.py`) | **Implemented Beta (`/admin` Continuous Lab)** |
| **Milestone 3: Grammatical ISL-to-English Translation** | Model continuous signing, non-manual grammatical markers (eyebrows, head nod/shake, mouthing), and Topic-Comment / SOV syntax reordering into fluent English | `build_continuous_ctc_prototype` (`Conv1D + BiGRU + CTC`) ready for sentence datasets (`ISLVT`, `ISL-CSLTR`, `iSign`) | **Research Roadmap** |

---

## 2. Why Concatenating Words != Grammatical ISL Translation

Indian Sign Language has its own linguistic grammar (for example, Subject–Object–Verb order, spatial verb agreement, and facial/head markers for questions and negation). Simply appending isolated outputs (`"HELLO" -> "YOU" -> "GOOD"`) emits **gloss sequences**, not fluent grammatical English sentences.

---

## 3. Research Architecture in Signa

1. **Temporal Motion Boundary Segmentation:** `compute_frame_motion_energy()` tracks normalized landmark velocity across frames; `ContinuousSignSegmenter` opens segments on motion/presence onset and closes boundaries on rest pauses or hand drops (`WER = 0.0` measured on concatenated held-out test streams).
2. **CTC Sequence Encoder Prototype (`build_continuous_ctc_prototype`):** Frame-wise `LayerNorm -> Conv1D(64) -> Dropout -> Bidirectional GRU -> Softmax(num_classes + 1)` ready for Connectionist Temporal Classification (CTC) training once multi-signer sentence corpora such as **ISLVT (`98mzk82wbb`)** or **ISL-CSLTR (`k7dd63d6n5`)** are supplied under `data/raw/`.
