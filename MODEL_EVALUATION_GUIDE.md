# Signa – Model Evaluation & Diagnostics Guide (Phase 10)

All Signa evaluation metrics are computed **strictly from real predictions on unseen held-out test data** (`X_test.npy`, `y_test.npy`) using `scikit-learn` and Matplotlib (`utils/evaluation.py`). Never present fabricated accuracy numbers or training-set scores as held-out evaluation.

---

## 1. Reported Metrics & Diagnostics

When running training (`python -m model.train`) or standalone evaluation (`python -m utils.evaluation`), Signa computes:

1. **Aggregate Classification Metrics (`evaluation_metrics.json`):**
   - `test_accuracy`: Overall held-out test split accuracy.
   - `macro_precision`, `macro_recall`, `macro_f1`: Unweighted class-balanced averages (important when classes have unequal sample counts!).
   - `weighted_precision`, `weighted_recall`, `weighted_f1`: Support-weighted scores.
   - `val_accuracy_best`, `val_loss_min`, `epochs_run`.
   - `split_strategy`: Explicitly flags `"session_grouped"` vs `"stratified_random"`.
2. **Per-Class Report & Weak-Class Advisor (`per_class_report.json`):**
   - Precision, Recall, F1-score, and test `support` per ISL class.
   - Automatically tags classes with `support < 3` (`Low Test Support`) or `f1 < 0.80` (`Needs More Data`) and suggests targeted data collection.
3. **Signer & Condition Breakdown (`condition_breakdown`):**
   - Uses `dataset/processed/test_metadata.json` to break down real test accuracy across `signer`, `lighting`, `hand_mode`, `background`, and `source`.
4. **Compiled CPU Inference Latency:**
   - Measures real mean and P95 single-sequence latency (`ms/seq`) via `@tf.function` graph execution matching `SignRecognizer`.
5. **Saved Visual Charts (`model/saved_model/`):**
   - `training_curves.png` — Training vs Validation accuracy and loss per epoch.
   - `confusion_matrix.png` — Test split confusion matrix heatmap.
   - `class_distribution.png` — Recorded sequence counts across classes.

---

## 2. Running Evaluation from Terminal or `/admin`

```powershell
# Re-evaluate active model in model/saved_model/ against dataset/processed/X_test.npy
python -m utils.evaluation
```

Or in private **`/admin` -> ML Training & ISL Admin Centre -> Evaluation & Benchmarks**, click **Re-Run Active Model Evaluation & Per-Class Report** to inspect charts, per-class F1 scores, and condition breakdowns visually.

---

## 3. Interpreting Baseline Results Honestly

On the preserved 4-class baseline (`v_20261216_181245` backed up at `model/saved_model/backups/baseline_4class_v_20261216_181245/`):
- **Dataset:** 53 sequences (`HELLO: 23`, `YES: 20`, `THANK_YOU: 6`, `NO: 4`), split into `34 train / 8 val / 11 test`.
- **Reported Split Strategy:** `stratified_random` (because classes currently span only 1–2 sessions each).
- **Important Caveat:** Although held-out test accuracy on those 11 samples is `100%` (`11/11`), `NO` and `THANK_YOU` have test support of `1` sample each and come from single recording sessions. Expanding each class to `>= 25` samples across `>= 3` signers/sessions is required before claiming generalizable accuracy.
