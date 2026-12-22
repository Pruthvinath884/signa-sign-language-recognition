# Signa – Model Deployment, Integration & Rollback Guide (Phases 9 & 10)

This guide defines how evaluated Signa models (both the **Dynamic Sequence GRU Classifier** and the optional **Static Fingerspelling Branch**) are safely integrated into the live web application without overwriting or disrupting the working production baseline until quality gates pass.

---

## 1. Safe Governance & Non-Destructive Promotion

- **Protected Active Baseline:** Original 4-class model files remain untouched inside:
  - `model/saved_model/backups/baseline_4class_v_20261216_181245/`
  - `model/saved_model/backups/pre_isl_expansion_<timestamp>/`
  - `model/saved_model/versions/v_20261216_181245/`
- **Candidate Staging:** Multi-stage runs write artifacts first under `model/saved_model/stages/<stage>/` and `model/saved_model/versions/<version_id>/` marked `"status": "candidate"`.
- **Backup-Before-Promote:** Calling `approve_and_promote_version(version_id)` creates an automatic `pre_promote_<timestamp>` snapshot inside `model/saved_model/backups/` before replacing active artifacts in `model/saved_model/`.

---

## 2. Dual-Branch Runtime Integration (`backend/recognition.py` & `backend/video_processor.py`)

1. **Primary Dynamic Branch (`gru_sign_model.keras` + `label_map.json`):** Evaluates real temporal hand-landmark sequences (`two_hands_rel` `136-D` or `single_hand` `63-D` matching the promoted model's `label_map.json`) via compiled `@tf.function`.
2. **Optional Static Branch (`static_sign_model.keras` + `static_label_map.json`):** Evaluates single normalized landmark frames (`136-D`) **strictly during stationary holds** (`compute_frame_motion_energy < 0.012` for `>= 5` consecutive frames AND dynamic GRU confidence `< confidence_threshold`), ensuring dynamic signs (`HELLO`, `YES`, `NO`, `THANK_YOU`, etc.) keep top priority without interference.
3. **Hot-Reload Without Restart:** `SignRecognizer.sync_with_disk()` tracks file modification timestamps on `label_map.json` and `static_label_map.json`. Starting the camera on `/` or clicking **Approve & Promote to Production** inside `/admin` immediately loads the promoted vocabulary across live sessions.
4. **Public Website Isolation:** Public `/` retains strictly `Home`, `Sign Recognition`, `About Signa`, and `Help / FAQ`, dynamically updating only the friendly **"Currently supported signs"** list from the actually deployed model's `all_supported_classes()`.

---

## 3. CLI Commands for Promotion & Rollback

```powershell
# Inspect all staged, candidate, and active model versions
python -c "import json; from backend.model_manager import list_model_versions; print(json.dumps(list_model_versions(), indent=2))"

# Promote an evaluated candidate version cleanly (automatically backs up active model first)
python -c "from backend.model_manager import approve_and_promote_version; approve_and_promote_version('<VERSION_ID>')"

# Roll back immediately to the original 4-class baseline model at any time
python -c "from backend.model_manager import approve_and_promote_version; approve_and_promote_version('v_20261216_181245')"
```
