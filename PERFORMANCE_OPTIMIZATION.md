# Signa – Performance Optimization & Measured Benchmarks (Phase 9)

Signa is engineered to run smoothly on standard laptop CPUs without requiring a dedicated GPU.

---

## 1. Optimization Techniques Applied

1. **Resolution & Camera Buffer Control (`backend/camera.py`):** Captures at `640 × 480` with `CAP_PROP_BUFFERSIZE = 1` so display and landmark threads process fresh frames cleanly.
2. **Configurable Frame Skipping (`backend/video_processor.py`):**
   - `DEFAULT_LANDMARK_STRIDE = 2`: Runs MediaPipe `HandLandmarker` every 2nd frame and reuses lightweight cached overlay coordinates in between.
   - `DEFAULT_INFERENCE_STRIDE = 3`: Runs sequence classification every 3rd valid frame instead of blocking every captured frame.
3. **O(1) Incremental Feature Caching (`SequenceBuffer` in `backend/preprocessing.py`):** Normalizes each arriving frame once (`O(1)`) across all feature modes (`63`, `126`, `136`, `176`) instead of re-normalizing all 30 frames before every inference step.
4. **Compiled Graph Inference (`@tf.function` in `backend/recognition.py`):** Traces fixed-signature TensorFlow inference functions for both the **Dynamic GRU** `(1, 30, 136)` and **Static Branch** `(1, 136)`, eliminating eager `.predict(...)` overhead (`6.26 ms` vs `106.62 ms`).
5. **Threaded Capture + Non-Blocking UI (`app.py`, `frontend/public_site.py`):** Runs OpenCV, MediaPipe, and TensorFlow inference inside a dedicated background daemon (`RealtimeVideoProcessor`), releasing camera handles via UI heartbeat (`5.0s`) and explicit stop controls.

---

## 2. Measured Before vs. After Benchmark (Promoted 52-Class GRU `v_20261220_200058_stage4_full52`)

Measured directly on this workstation via `python -m utils.benchmark --frames 60` (`2026-12-22T10:38:55`, saved to `model/saved_model/benchmarks/latest_benchmark.json`):

| Metric | Baseline Unoptimized (`stride=1`, `.predict()`, re-norm) | Optimized Signa Pipeline (`stride=2/3`, `SequenceBuffer`, `@tf.function`) | Change / Gain |
| :--- | :---: | :---: | :---: |
| **Effective Processing Throughput** | `11.93 FPS` | **`64.69 FPS`** | **`5.42×` faster** |
| **Average Per-Frame Latency** | `83.82 ms` | **`15.46 ms`** | **`81.6%` lower latency** |
| **P95 Frame Latency** | `168.74 ms` | **`33.56 ms`** | **`80.1%` reduction** |
| **Model Inference Time / Step** | `106.62 ms` | **`6.26 ms`** | **`17.0×` faster inference** |
| **MediaPipe Time / Processed Frame** | `27.36 ms` | `24.51 ms` | Strided (`1/2` frames) |
| **Process RSS Memory** | `592.3 MB` | `593.2 MB` | Stable (+0.9 MB) |
| **Process CPU Utilization** | `123.7%` | `117.9%` | Lower CPU utilization |

---

## 3. Re-Run Benchmark Locally

```powershell
python -m utils.benchmark --frames 60 --landmark-stride 2 --inference-stride 3
```
