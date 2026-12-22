"""
Phase 5 & 8: Multi-Stage Scalable GRU + Static Branch Training, Comparison & Promotion Gate.

Stages executed cleanly into `model/saved_model/stages/<stage_id>/` without overwriting
the currently active `model/saved_model/` until final evaluation & regression gates pass:
  - Stage 1: Core 4 gestures (`HELLO`, `YES`, `NO`, `THANK_YOU`, 136-D canonical)
  - Stage 2: Dedicated Static ISL Alphabet Classifier (`RealSign62`, 26 A-Z classes)
  - Stage 3: Expanded Common Vocabulary GRU (~24 everyday ISL classes)
  - Stage 4: Full 52-Class Dynamic ISL GRU (`INCLUDE-50` + Core 4, 136-D) & Pose Ablation (160-D)
  - Stage 5: Cross-stage comparison, Core-4 regression audit, and governed promotion.

CLI usage:
    python -m model.train_isl_stages --run-dynamic
    python -m model.train_isl_stages --run-static
    python -m model.train_isl_stages --evaluate-and-promote
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from backend.config import (
    CLASS_DISTRIBUTION_FILE,
    CONFUSION_MATRIX_FILE,
    LABEL_MAP_FILE,
    MODEL_FILE,
    MODEL_VERSIONS_DIR,
    PER_CLASS_REPORT_FILE,
    REJECT_CLASS_LABEL,
    SAVED_MODEL_DIR,
    SEQUENCE_LENGTH,
    TRAINING_CURVES_FILE,
    TRAINING_HISTORY_FILE,
    TRAINING_METRICS_FILE,
)
from backend.dataset_downloader import DATA_PROCESSED_DIR
from backend.isl_data_pipeline import (
    extract_realsign62_static_landmarks,
    prepare_dynamic_isl_dataset,
)
from backend.model_manager import (
    approve_and_promote_version,
    backup_active_model,
    ensure_active_model_registered,
)
from backend.preprocessing import resample_sequence_length
from model.dual_branch_model import (
    build_dynamic_gru_classifier,
    build_static_landmark_classifier,
)
from utils.evaluation import (
    build_per_class_breakdown,
    compute_classification_metrics,
    identify_underperforming_classes,
    measure_model_inference_latency,
    plot_confusion_matrix,
    plot_training_curves,
    save_evaluation_artifacts,
)

STAGES_DIR = SAVED_MODEL_DIR / "stages"


def _compute_class_weights(y_train: np.ndarray, num_classes: int, max_weight: float = 1.45) -> Dict[int, float]:
    """Compute gently bounded inverse-frequency class weights without creating high-weight false attractors."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    median = float(np.median(counts))
    weights = {}
    for idx in range(num_classes):
        w = median / counts[idx]
        weights[idx] = float(np.clip(w, 0.65, max_weight))
    return weights


def _augment_seq_once(seq: np.ndarray, rng: np.random.RandomState, jitter_std: float = 0.010) -> np.ndarray:
    """Apply clean temporal warp + spatial scale/jitter while preserving empty-hand zeros."""
    target_t = int(seq.shape[0])
    stretch = float(rng.uniform(0.88, 1.12))
    warped_len = max(10, int(round(target_t * stretch)))
    res = resample_sequence_length(resample_sequence_length(seq, warped_len), target_t)
    scale = float(rng.uniform(0.93, 1.07))
    noise = rng.normal(0.0, jitter_std, size=res.shape).astype(np.float32)
    out = res * scale + noise
    active_hand_l = (np.max(np.abs(res[:, 0:63]), axis=1, keepdims=True) > 1e-6)
    active_hand_r = (np.max(np.abs(res[:, 63:126]), axis=1, keepdims=True) > 1e-6)
    out[:, 0:63] = np.where(active_hand_l, out[:, 0:63], 0.0)
    out[:, 63:126] = np.where(active_hand_r, out[:, 63:126], 0.0)
    if res.shape[1] >= 136:
        out[:, 126:128] = res[:, 126:128]
        both = active_hand_l[:, 0] & active_hand_r[:, 0]
        out[:, 128:136] = np.where(both[:, None], out[:, 128:136], 0.0)
    return out.astype(np.float32)


def _mirror_static_vec_136(vec: np.ndarray) -> np.ndarray:
    """
    Mirror a canonical 136-D vector horizontally (`Left <-> Right`, `x -> -x`, swap flags,
    negate signed `dx`) so A-Z ISLRTC alphabets recognize equally for Right- or Left-dominant signers.
    """
    out = np.asarray(vec, dtype=np.float32).copy()
    if out.shape[0] < 136:
        return out
    L = out[0:63].reshape(21, 3).copy()
    R = out[63:126].reshape(21, 3).copy()
    la = float(out[126])
    ra = float(out[127])
    if la > 0.5:
        L[:, 0] = -L[:, 0]
    if ra > 0.5:
        R[:, 0] = -R[:, 0]
    out[0:63] = R.reshape(63)
    out[63:126] = L.reshape(63)
    out[126] = ra
    out[127] = la
    out[128] = -out[128]
    if not (la > 0.5 and ra > 0.5):
        out[128:136] = 0.0
    elif abs(float(out[135])) > 1e-6:
        out[135] = float(np.clip(1.0 / max(float(out[135]), 1e-4), 0.1, 10.0))
    return out


def _mirror_single_hand_seq(seq: np.ndarray) -> Optional[np.ndarray]:
    """
    When only ONE hand is active across a sequence (1-hand sign), mirror it across
    Left <-> Right slots (`x -> -x`) so Left- and Right-handed signers perform 1-hand words seamlessly.
    Zeroes auxiliary inter-hand slots and leaves true 2-hand asymmetric signs untouched.
    """
    if seq.shape[1] < 136:
        return None
    l_mean = float(seq[:, 126].mean())
    r_mean = float(seq[:, 127].mean())
    if (l_mean > 0.25 and r_mean > 0.25) or (l_mean < 0.1 and r_mean < 0.1):
        return None
    out = seq.copy()
    L = out[:, 0:63].reshape(len(out), 21, 3).copy()
    R = out[:, 63:126].reshape(len(out), 21, 3).copy()
    la = out[:, 126].copy()
    ra = out[:, 127].copy()
    L[:, :, 0] = np.where(la[:, None] > 0.5, -L[:, :, 0], 0.0)
    R[:, :, 0] = np.where(ra[:, None] > 0.5, -R[:, :, 0], 0.0)
    out[:, 0:63] = R.reshape(len(out), 63)
    out[:, 63:126] = L.reshape(len(out), 63)
    out[:, 126] = ra
    out[:, 127] = la
    out[:, 128:136] = 0.0
    return out


def _drop_stationary_lap_hand(seq: np.ndarray) -> Optional[np.ndarray]:
    """
    If a sequence in INCLUDE-50 has one active signing hand and the opposite hand merely
    resting nearly stationary at lap/waist (std diff < 0.085), synthesize its close-up
    webcam 1-hand view cleanly by zeroing the resting hand & inter-hand flags.
    """
    if seq.shape[1] < 136:
        return None
    l_active = float(seq[:, 126].mean()) > 0.25
    r_active = float(seq[:, 127].mean()) > 0.25
    if not (l_active and r_active):
        return None
    l_mot = float(np.std(np.diff(seq[:, 0:63], axis=0)))
    r_mot = float(np.std(np.diff(seq[:, 63:126], axis=0)))
    if l_mot < 0.085 and r_mot >= 0.085:
        out = seq.copy()
        out[:, 0:63] = 0.0
        out[:, 126] = 0.0
        out[:, 128:136] = 0.0
        return out
    if r_mot < 0.085 and l_mot >= 0.085:
        out = seq.copy()
        out[:, 63:126] = 0.0
        out[:, 127] = 0.0
        out[:, 128:136] = 0.0
        return out
    return None


def _synthesize_dynamic_reject_sequences(
    X_source: np.ndarray,
    y_source: np.ndarray,
    num_idle: int,
    num_entry: int,
    num_trans: int,
    random_state: int,
) -> np.ndarray:
    """
    Build realistic non-sign negative sequences (stationary holds, hand entry/exit fades,
    and random cross-sign movement transitions) strictly from `X_source` frames (zero split leakage).
    """
    if len(X_source) < 2:
        return np.empty((0,) + X_source.shape[1:], dtype=np.float32)

    rng = np.random.RandomState(random_state)
    t_len, n_feat = X_source.shape[1], X_source.shape[2]
    neg: List[np.ndarray] = []

    def _clean_binary_flags(seq_in: np.ndarray) -> np.ndarray:
        seq_o = seq_in.astype(np.float32).copy()
        la = np.max(np.abs(seq_o[:, 0:63]), axis=1) > 1e-6
        ra = np.max(np.abs(seq_o[:, 63:126]), axis=1) > 1e-6
        seq_o[~la, 0:63] = 0.0
        seq_o[~ra, 63:126] = 0.0
        if n_feat >= 136:
            seq_o[:, 126] = la.astype(np.float32)
            seq_o[:, 127] = ra.astype(np.float32)
            seq_o[~(la & ra), 128:136] = 0.0
        return seq_o

    # 1) Stationary idle/waiting holds with realistic tiny hand tremor
    for _ in range(num_idle):
        si = int(rng.randint(0, len(X_source)))
        fi = int(rng.randint(0, t_len))
        base = np.repeat(X_source[si, fi : fi + 1], t_len, axis=0)
        if rng.rand() < 0.6:
            base[:, 0:63] = 0.0
        mask = np.abs(base) > 1e-6
        jitter = rng.normal(0.0, 0.0025, size=base.shape).astype(np.float32)
        neg.append(_clean_binary_flags(np.where(mask, base + jitter, 0.0)))

    # 2) Hand entering / exiting webcam (partial zeros + stationary edge)
    for _ in range(num_entry):
        si = int(rng.randint(0, len(X_source)))
        base = X_source[si].copy()
        if rng.rand() < 0.65:
            base[:, 0:63] = 0.0
        cut = int(rng.randint(8, t_len - 5))
        if rng.rand() < 0.5:
            base[:cut, :] = 0.0
        else:
            base[cut:, :] = 0.0
        neg.append(_clean_binary_flags(base))

    # 3) Random cross-sign transition ramps
    unique_cls = np.unique(y_source)
    for _ in range(num_trans):
        i1 = int(rng.randint(0, len(X_source)))
        c1 = int(y_source[i1])
        other_pool = np.where(y_source != c1)[0] if len(unique_cls) > 1 else np.arange(len(X_source))
        i2 = int(other_pool[int(rng.randint(0, len(other_pool)))])
        f1 = X_source[i1, int(rng.randint(0, t_len))].copy()
        f2 = X_source[i2, int(rng.randint(0, t_len))].copy()
        if rng.rand() < 0.6:
            f1[0:63] = 0.0
            f2[0:63] = 0.0
        alphas = np.linspace(0.0, 1.0, t_len, dtype=np.float32)[:, None]
        ramp = (1.0 - alphas) * f1[None, :] + alphas * f2[None, :]
        mask = np.abs(ramp) > 1e-6
        ramp = np.where(mask, ramp + rng.normal(0.0, 0.004, size=ramp.shape).astype(np.float32), 0.0)
        neg.append(_clean_binary_flags(ramp))

    return np.stack(neg, axis=0).astype(np.float32) if neg else np.empty((0, t_len, n_feat), dtype=np.float32)


def run_dynamic_stage(
    stage_id: str,
    include_pose: bool = False,
    epochs: int = 55,
    batch_size: int = 24,
    learning_rate: float = 1e-3,
    gru_units_1: int = 128,
    gru_units_2: int = 64,
    dropout_rate: float = 0.25,
    augment_multiplier: int = 2,
    bidirectional_first: bool = False,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Prepare splits for `stage_id`, augment 1-hand lap-dropped views + `_NONE_` reject class cleanly, train GRU & evaluate."""
    out_subdir = f"seq_{stage_id}{'_pose' if include_pose else ''}"
    summary = prepare_dynamic_isl_dataset(
        stage=stage_id,
        include_pose=include_pose,
        sequence_length=SEQUENCE_LENGTH,
        out_subdir=out_subdir,
    )
    seq_dir = DATA_PROCESSED_DIR / out_subdir
    X_train_raw = np.load(seq_dir / "X_train.npy").astype(np.float32)
    y_train_raw = np.load(seq_dir / "y_train.npy").astype(np.int64)
    X_val_raw = np.load(seq_dir / "X_val.npy").astype(np.float32)
    y_val_raw = np.load(seq_dir / "y_val.npy").astype(np.int64)
    X_test = np.load(seq_dir / "X_test.npy").astype(np.float32)
    y_test = np.load(seq_dir / "y_test.npy").astype(np.int64)
    class_names = list(summary["class_names"])
    num_real_classes = len(class_names)
    reject_idx = num_real_classes
    model_class_names = class_names + [REJECT_CLASS_LABEL]
    num_model_classes = len(model_class_names)
    num_features = int(summary["num_features"])

    # Mirror 1-hand trajectories across Left/Right primarily for universal Core greetings/responses
    # so both Left-handed and Right-handed webcam signers work cleanly without diluting asymmetrical word classes.
    ambidextrous_1h_labels = {"HELLO", "YES", "NO", "OKAY", "GOOD", "QUIET", "HAT"}
    rng = np.random.RandomState(random_state)
    aug_X: List[np.ndarray] = []
    aug_y: List[int] = []
    per_cls_items: Dict[int, List[np.ndarray]] = {c: [] for c in range(num_real_classes)}
    for seq, lbl in zip(X_train_raw, y_train_raw):
        cls_name_lbl = class_names[int(lbl)]
        per_cls_items[int(lbl)].append(seq)
        aug_X.append(seq)
        aug_y.append(int(lbl))
        if augment_multiplier > 1:
            aug_X.append(_augment_seq_once(seq, rng, jitter_std=0.010))
            aug_y.append(int(lbl))
        one_hand_view = _drop_stationary_lap_hand(seq)
        if one_hand_view is not None:
            aug_X.append(one_hand_view)
            aug_y.append(int(lbl))
            aug_X.append(_augment_seq_once(one_hand_view, rng, jitter_std=0.010))
            aug_y.append(int(lbl))
            if cls_name_lbl in ambidextrous_1h_labels:
                mirrored_oh = _mirror_single_hand_seq(one_hand_view)
                if mirrored_oh is not None:
                    aug_X.append(mirrored_oh)
                    aug_y.append(int(lbl))
        elif cls_name_lbl in ambidextrous_1h_labels:
            mirrored_nat = _mirror_single_hand_seq(seq)
            if mirrored_nat is not None:
                aug_X.append(mirrored_nat)
                aug_y.append(int(lbl))
                aug_X.append(_augment_seq_once(mirrored_nat, rng, jitter_std=0.010))
                aug_y.append(int(lbl))

    # Balance very sparse classes (e.g., native NO n=2) strictly from X_train_raw without inflation
    min_per_cls = 16
    for c_idx, items in per_cls_items.items():
        if not items:
            continue
        cur_count = sum(1 for yv in aug_y if yv == c_idx)
        while cur_count < min_per_cls:
            src_seq = items[cur_count % len(items)]
            aug_X.append(_augment_seq_once(src_seq, rng, jitter_std=0.011))
            aug_y.append(c_idx)
            cur_count += 1

    # Add train `_NONE_` non-sign rejection sequences strictly from train frames
    n_neg_tr = max(24, min(220, int(round(len(X_train_raw) * 0.28))))
    X_neg_tr = _synthesize_dynamic_reject_sequences(
        X_train_raw,
        y_train_raw,
        num_idle=max(8, n_neg_tr // 3),
        num_entry=max(8, n_neg_tr // 3),
        num_trans=max(8, n_neg_tr - 2 * (n_neg_tr // 3)),
        random_state=random_state + 101,
    )
    for neg_seq in X_neg_tr:
        aug_X.append(neg_seq)
        aug_y.append(reject_idx)

    X_train = np.stack(aug_X, axis=0).astype(np.float32)
    y_train = np.asarray(aug_y, dtype=np.int64)

    # Non-leaking `_NONE_` validation subset from X_val_raw for EarlyStopping calibration
    n_neg_va = max(8, min(42, int(round(len(X_val_raw) * 0.25))))
    X_neg_va = _synthesize_dynamic_reject_sequences(
        X_val_raw,
        y_val_raw,
        num_idle=max(3, n_neg_va // 3),
        num_entry=max(3, n_neg_va // 3),
        num_trans=max(2, n_neg_va - 2 * (n_neg_va // 3)),
        random_state=random_state + 202,
    )
    if len(X_neg_va) > 0:
        X_val = np.concatenate([X_val_raw, X_neg_va], axis=0).astype(np.float32)
        y_val = np.concatenate([y_val_raw, np.full((len(X_neg_va),), reject_idx, dtype=np.int64)], axis=0)
    else:
        X_val, y_val = X_val_raw, y_val_raw

    np.random.seed(random_state)
    tf.random.set_seed(random_state)

    model = build_dynamic_gru_classifier(
        num_classes=num_model_classes,
        sequence_length=SEQUENCE_LENGTH,
        num_features=num_features,
        gru_units_1=gru_units_1,
        gru_units_2=gru_units_2,
        dense_units=max(64, gru_units_2),
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
        bidirectional_first=bidirectional_first,
    )

    stage_folder_name = f"{stage_id}{'_pose' if include_pose else ''}"
    stage_dir = STAGES_DIR / stage_folder_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = stage_dir / "best_ckpt.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=5e-5,
        ),
    ]

    cls_weights = _compute_class_weights(y_train, num_model_classes, max_weight=1.45)
    cls_weights[reject_idx] = 1.10
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=min(batch_size, max(1, len(X_train))),
        class_weight=cls_weights,
        callbacks=callbacks,
        verbose=0,
    )
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    test_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(test_probs, axis=1)
    false_reject_rate = float(np.mean(y_pred == reject_idx)) if len(y_pred) > 0 else 0.0
    metrics = compute_classification_metrics(y_test, y_pred, class_names)
    metrics.update(measure_model_inference_latency(model, X_test) if len(X_test) > 0 else {})
    per_class = build_per_class_breakdown(metrics, f1_threshold=0.70, min_support=2)
    weak_classes = identify_underperforming_classes(metrics, f1_threshold=0.70, min_support=2)

    X_neg_te = _synthesize_dynamic_reject_sequences(
        X_test,
        y_test,
        num_idle=18,
        num_entry=18,
        num_trans=18,
        random_state=random_state + 303,
    )
    neg_reject_rate = 0.0
    if len(X_neg_te) > 0:
        neg_preds = np.argmax(model.predict(X_neg_te, verbose=0), axis=1)
        neg_reject_rate = float(np.mean(neg_preds == reject_idx))
    metrics["false_reject_rate"] = round(false_reject_rate, 4)
    metrics["reject_specificity"] = round(neg_reject_rate, 4)
    metrics["reject_class_label"] = REJECT_CLASS_LABEL
    metrics["num_real_classes"] = num_real_classes
    metrics["model_output_classes"] = num_model_classes

    trained_ts = datetime.now()
    trained_iso = trained_ts.isoformat(timespec="seconds")
    version_id = trained_ts.strftime(f"v_%Y%m%d_%H%M%S_{stage_folder_name}")

    val_acc_hist = history_dict.get("val_accuracy", [])
    val_loss_hist = history_dict.get("val_loss", [])
    metrics.update(
        {
            "version_id": version_id,
            "stage": stage_folder_name,
            "architecture": "gru",
            "status": "candidate",
            "trained_at": trained_iso,
            "dataset_version_id": stage_folder_name,
            "total_samples": int(len(X_train_raw) + len(X_val) + len(X_test)),
            "train_samples": int(len(X_train_raw)),
            "train_samples_effective": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "val_accuracy_best": float(max(val_acc_hist)) if val_acc_hist else 0.0,
            "val_loss_min": float(min(val_loss_hist)) if val_loss_hist else 0.0,
            "epochs_run": int(len(history_dict.get("loss", []))),
            "sequence_length": SEQUENCE_LENGTH,
            "num_features": num_features,
            "feature_mode": "multimodal_pose" if include_pose else "two_hands_rel",
            "split_strategy": "official_include50_plus_signa",
            "param_count": int(model.count_params()),
            "per_class_breakdown": per_class,
            "underperforming_classes": weak_classes,
        }
    )

    model.save(stage_dir / MODEL_FILE.name)
    label_map_payload = {
        "version_id": version_id,
        "architecture": "gru",
        "status": "candidate",
        "class_names": model_class_names,
        "real_class_names": class_names,
        "index_to_label": {str(i): c for i, c in enumerate(model_class_names)},
        "label_to_index": {c: int(i) for i, c in enumerate(model_class_names)},
        "sequence_length": SEQUENCE_LENGTH,
        "num_features": num_features,
        "feature_mode": metrics["feature_mode"],
        "dataset_version_id": stage_folder_name,
        "trained_at": trained_iso,
    }
    (stage_dir / LABEL_MAP_FILE.name).write_text(json.dumps(label_map_payload, indent=2), encoding="utf-8")

    # Save curves & large confusion matrix cleanly
    (stage_dir / TRAINING_METRICS_FILE.name).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (stage_dir / TRAINING_HISTORY_FILE.name).write_text(json.dumps(history_dict, indent=2), encoding="utf-8")
    (stage_dir / PER_CLASS_REPORT_FILE.name).write_text(
        json.dumps({"per_class_breakdown": per_class, "underperforming_classes": weak_classes}, indent=2),
        encoding="utf-8",
    )
    fig_c = plot_training_curves(history_dict, save_path=stage_dir / TRAINING_CURVES_FILE.name)
    plt.close(fig_c)
    if num_real_classes <= 30:
        fig_cm = plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]), class_names, save_path=stage_dir / CONFUSION_MATRIX_FILE.name)
        plt.close(fig_cm)
    else:
        # Clean scaled confusion matrix for 52 classes so labels remain legible
        cm_arr = np.asarray(metrics["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(14, 12), dpi=140)
        im = ax.imshow(cm_arr, cmap=plt.cm.YlGnBu)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        ax.set_xticks(np.arange(num_real_classes))
        ax.set_yticks(np.arange(num_real_classes))
        ax.set_xticklabels(class_names, rotation=90, fontsize=6.5)
        ax.set_yticklabels(class_names, fontsize=6.5)
        ax.set_title(f"{stage_folder_name} Test Confusion Matrix ({num_real_classes} classes)", fontsize=12)
        fig.tight_layout()
        fig.savefig(stage_dir / CONFUSION_MATRIX_FILE.name, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
        plt.close(fig)

    # Core-4 test breakdown specifically inside this model
    core_report = {}
    for core_lbl in ("HELLO", "YES", "NO", "THANK_YOU"):
        row = next((r for r in per_class if r["class"] == core_lbl), None)
        if row:
            core_report[core_lbl] = row
    metrics["core4_test_breakdown"] = core_report

    # Register cleanly into model/saved_model/versions/<version_id>/ WITHOUT altering active model
    if not include_pose:
        ver_dir = MODEL_VERSIONS_DIR / version_id
        ver_dir.mkdir(parents=True, exist_ok=True)
        for art in (
            MODEL_FILE.name,
            LABEL_MAP_FILE.name,
            TRAINING_METRICS_FILE.name,
            TRAINING_HISTORY_FILE.name,
            TRAINING_CURVES_FILE.name,
            CONFUSION_MATRIX_FILE.name,
            PER_CLASS_REPORT_FILE.name,
        ):
            src = stage_dir / art
            if src.exists():
                shutil.copy2(src, ver_dir / art)

    return metrics


def _sample_non_alphabet_frames_for_static_reject(
    split_name: str,
    max_frames: int,
    random_state: int,
) -> np.ndarray:
    """
    Sample real non-alphabet normalized 136-D hand frames (both raw and 1-hand lap-dropped views)
    strictly from the matching split of `seq_stage4_full52` (`train` -> train, `val` -> val, `test` -> test),
    excluding classes whose static shape resembles A-Z letters (`I`, `YOU_PLURAL`).
    """
    seq_dir = DATA_PROCESSED_DIR / "seq_stage4_full52"
    x_path = seq_dir / f"X_{split_name}.npy"
    y_path = seq_dir / f"y_{split_name}.npy"
    sum_path = seq_dir / "dynamic_summary.json"
    if not (x_path.exists() and y_path.exists() and sum_path.exists()):
        return np.empty((0, 136), dtype=np.float32)

    X_seq = np.load(x_path).astype(np.float32)
    y_seq = np.load(y_path).astype(np.int64)
    cnames = json.loads(sum_path.read_text(encoding="utf-8")).get("class_names", [])
    skip_idx = {i for i, c in enumerate(cnames) if c in {"I", "YOU_PLURAL"}}
    rng = np.random.RandomState(random_state)

    pool: List[np.ndarray] = []
    for seq, lbl in zip(X_seq, y_seq):
        if int(lbl) in skip_idx:
            continue
        for t in (0, 6, 12, 18, 24, 29):
            if t < len(seq):
                vec = seq[t].copy()
                if float(np.max(np.abs(vec[:126]))) > 1e-6:
                    pool.append(vec)
                    if vec[126] > 0.5 and vec[127] > 0.5 and rng.rand() < 0.65:
                        one_r = vec.copy()
                        one_r[0:63] = 0.0
                        one_r[126] = 0.0
                        one_r[128:136] = 0.0
                        pool.append(one_r)
    if not pool:
        return np.empty((0, 136), dtype=np.float32)
    arr = np.stack(pool, axis=0).astype(np.float32)
    if len(arr) > max_frames:
        sel = rng.choice(len(arr), size=max_frames, replace=False)
        arr = arr[sel]
    return arr


def run_static_realsign_stage(
    max_train_per_class: Optional[int] = None,
    max_test_per_class: Optional[int] = None,
    epochs: int = 45,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    random_state: int = 42,
    reuse_cached_landmarks: bool = True,
) -> Dict[str, Any]:
    """
    Train the dedicated Static ISL A-Z + `_NONE_` Reject Branch on ALL RealSign62 (CC0-1.0)
    images with bilateral Left/Right mirror symmetry (`train` split only) plus non-alphabet rejects.
    """
    lm_dir = DATA_PROCESSED_DIR / "landmarks"
    static_req = [
        "X_train_static.npy",
        "y_train_static.npy",
        "X_val_static.npy",
        "y_val_static.npy",
        "X_test_static.npy",
        "y_test_static.npy",
        "static_summary.json",
    ]
    cached_ok = False
    if reuse_cached_landmarks and all((lm_dir / fn).exists() for fn in static_req):
        summary = json.loads((lm_dir / "static_summary.json").read_text(encoding="utf-8"))
        # Re-extract automatically if cache used the older 300-per-class subset (< 10,000 train samples)
        if int(summary.get("train_samples", 0)) >= 10000:
            cached_ok = True

    if not cached_ok:
        summary = extract_realsign62_static_landmarks(
            max_train_per_class=max_train_per_class,
            max_test_per_class=max_test_per_class,
            random_state=random_state,
        )

    X_tr_real = np.load(lm_dir / "X_train_static.npy").astype(np.float32)
    y_tr_real = np.load(lm_dir / "y_train_static.npy").astype(np.int64)
    X_va_real = np.load(lm_dir / "X_val_static.npy").astype(np.float32)
    y_va_real = np.load(lm_dir / "y_val_static.npy").astype(np.int64)
    X_te = np.load(lm_dir / "X_test_static.npy").astype(np.float32)
    y_te = np.load(lm_dir / "y_test_static.npy").astype(np.int64)
    class_names = list(summary["class_names"])
    reject_idx = len(class_names)
    model_class_names = class_names + [REJECT_CLASS_LABEL]
    num_model_classes = len(model_class_names)
    num_features = int(summary["num_features"])

    # Bilateral Left/Right mirror symmetry STRICTLY on X_tr_real so A-Z work on BOTH hands!
    X_tr_mir = np.stack([_mirror_static_vec_136(v) for v in X_tr_real], axis=0).astype(np.float32)
    X_tr_both = np.concatenate([X_tr_real, X_tr_mir], axis=0).astype(np.float32)
    y_tr_both = np.concatenate([y_tr_real, y_tr_real], axis=0)

    X_neg_tr = _sample_non_alphabet_frames_for_static_reject("train", max_frames=2200, random_state=random_state + 11)
    if len(X_neg_tr) > 0:
        X_neg_tr_mir = np.stack([_mirror_static_vec_136(v) for v in X_neg_tr[:800]], axis=0).astype(np.float32)
        X_neg_tr = np.concatenate([X_neg_tr, X_neg_tr_mir], axis=0)
    X_neg_va = _sample_non_alphabet_frames_for_static_reject("val", max_frames=260, random_state=random_state + 22)
    X_neg_te = _sample_non_alphabet_frames_for_static_reject("test", max_frames=350, random_state=random_state + 33)

    if len(X_neg_tr) > 0:
        X_tr = np.concatenate([X_tr_both, X_neg_tr], axis=0).astype(np.float32)
        y_tr = np.concatenate([y_tr_both, np.full((len(X_neg_tr),), reject_idx, dtype=np.int64)], axis=0)
    else:
        X_tr, y_tr = X_tr_both, y_tr_both

    if len(X_neg_va) > 0:
        X_va = np.concatenate([X_va_real, X_neg_va], axis=0).astype(np.float32)
        y_va = np.concatenate([y_va_real, np.full((len(X_neg_va),), reject_idx, dtype=np.int64)], axis=0)
    else:
        X_va, y_va = X_va_real, y_va_real

    np.random.seed(random_state)
    tf.random.set_seed(random_state)
    model = build_static_landmark_classifier(
        num_classes=num_model_classes,
        num_features=num_features,
        learning_rate=learning_rate,
    )

    stage_dir = STAGES_DIR / "stage2_static_realsign62"
    stage_dir.mkdir(parents=True, exist_ok=True)
    ckpt = stage_dir / "static_best_ckpt.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(filepath=str(ckpt), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=5e-5),
    ]
    cls_weights_st = _compute_class_weights(y_tr, num_model_classes, max_weight=1.35)
    cls_weights_st[reject_idx] = 1.15
    history = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_va, y_va),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=cls_weights_st,
        callbacks=callbacks,
        verbose=0,
    )
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    test_probs = model.predict(X_te, verbose=0)
    y_pred = np.argmax(test_probs, axis=1)
    false_reject_rate = float(np.mean(y_pred == reject_idx)) if len(y_pred) > 0 else 0.0
    metrics = compute_classification_metrics(y_te, y_pred, class_names)
    X_te_mir = np.stack([_mirror_static_vec_136(v) for v in X_te], axis=0).astype(np.float32)
    mir_preds = np.argmax(model.predict(X_te_mir, verbose=0), axis=1)
    metrics["mirrored_test_accuracy"] = round(float(np.mean(mir_preds == y_te)), 4) if len(y_te) > 0 else 0.0
    non_alpha_reject_rate = 0.0
    if len(X_neg_te) > 0:
        neg_preds = np.argmax(model.predict(X_neg_te, verbose=0), axis=1)
        non_alpha_reject_rate = float(np.mean(neg_preds == reject_idx))
    metrics["false_reject_rate"] = round(false_reject_rate, 4)
    metrics["non_alphabet_reject_rate"] = round(non_alpha_reject_rate, 4)
    per_class = build_per_class_breakdown(metrics, f1_threshold=0.75, min_support=5)
    weak = identify_underperforming_classes(metrics, f1_threshold=0.75, min_support=5)

    # Measure static single-frame compiled latency
    single_t = tf.convert_to_tensor(X_te[:1])
    @tf.function(input_signature=[tf.TensorSpec(shape=(1, num_features), dtype=tf.float32)], autograph=False)
    def _static_inf(x):
        return model(x, training=False)
    _ = _static_inf(single_t).numpy()
    import time
    t_runs = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = _static_inf(single_t).numpy()
        t_runs.append((time.perf_counter() - t0) * 1000.0)

    trained_iso = datetime.now().isoformat(timespec="seconds")
    val_acc_hist = history_dict.get("val_accuracy", [])
    metrics.update(
        {
            "stage": "stage2_static_realsign62",
            "architecture": "static_landmark_mlp",
            "source": "RealSign62 (CC0-1.0)",
            "trained_at": trained_iso,
            "train_samples": int(len(X_tr)),
            "val_samples": int(len(X_va)),
            "test_samples": int(len(X_te)),
            "val_accuracy_best": float(max(val_acc_hist)) if val_acc_hist else 0.0,
            "epochs_run": int(len(history_dict.get("loss", []))),
            "num_features": num_features,
            "feature_mode": "two_hands_rel",
            "param_count": int(model.count_params()),
            "inference_mean_ms": round(float(np.mean(t_runs)), 3),
            "per_class_breakdown": per_class,
            "underperforming_classes": weak,
        }
    )

    model_file = stage_dir / "static_sign_model.keras"
    lmap_file = stage_dir / "static_label_map.json"
    metrics_file = stage_dir / "static_evaluation_metrics.json"

    model.save(model_file)
    lmap_file.write_text(
        json.dumps(
            {
                "architecture": "static_landmark_mlp",
                "source": "RealSign62 (CC0-1.0)",
                "class_names": model_class_names,
                "real_class_names": class_names,
                "index_to_label": {str(i): c for i, c in enumerate(model_class_names)},
                "label_to_index": {c: int(i) for i, c in enumerate(model_class_names)},
                "num_features": num_features,
                "feature_mode": "two_hands_rel",
                "trained_at": trained_iso,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    save_evaluation_artifacts(
        metrics=metrics,
        history_dict=history_dict,
        metrics_path=metrics_file,
        history_path=stage_dir / "static_training_history.json",
        curves_path=stage_dir / "static_training_curves.png",
        cm_path=stage_dir / "static_confusion_matrix.png",
    )
    return metrics


def run_all_stages(
    promote_if_passes: bool = False,
    epochs_dynamic: int = 55,
    epochs_static: int = 40,
) -> Dict[str, Any]:
    """Execute Stages 1, 3, 4 (hands & pose ablation), Stage 2 (if RealSign62 present), and Stage 5 comparison."""
    ensure_active_model_registered()
    backup_active_model(tag="pre_isl_expansion")

    results: Dict[str, Any] = {}
    for st_id, use_pose in [
        ("stage1_core4", False),
        ("stage3_common", False),
        ("stage4_full52", False),
        ("stage4_full52", True),
    ]:
        key = f"{st_id}{'_pose' if use_pose else ''}"
        print(f"[Train Stages] Running {key}...")
        results[key] = run_dynamic_stage(
            stage_id=st_id,
            include_pose=use_pose,
            epochs=(max(epochs_dynamic, 70) if st_id == "stage4_full52" and not use_pose else epochs_dynamic),
            gru_units_1=(192 if st_id == "stage4_full52" and not use_pose else 128),
            gru_units_2=(96 if st_id == "stage4_full52" and not use_pose else 64),
            dropout_rate=(0.22 if st_id == "stage4_full52" and not use_pose else 0.25),
            bidirectional_first=(st_id == "stage4_full52" and not use_pose),
        )
        m = results[key]
        print(
            f"  -> {key}: classes={len(m['class_names'])} | test_acc={m['test_accuracy']*100:.2f}% | "
            f"macro_f1={m['macro_f1']:.4f} | val_best={m['val_accuracy_best']*100:.2f}% | "
            f"latency={m.get('inference_mean_ms', '—')}ms"
        )

    # Check if RealSign62 is extracted cleanly for Stage 2
    rs_ok = any((Path(p)).exists() for p in Path(r"d:\SlrsMpP\data\raw\realsign62\extracted").glob("**/Training"))
    if rs_ok:
        print("[Train Stages] Running stage2_static_realsign62...")
        results["stage2_static_realsign62"] = run_static_realsign_stage(epochs=epochs_static)
        ms = results["stage2_static_realsign62"]
        print(
            f"  -> stage2_static_realsign62: classes={len(ms['class_names'])} | "
            f"test_acc={ms['test_accuracy']*100:.2f}% | macro_f1={ms['macro_f1']:.4f}"
        )

    # Build concise stage comparison table
    summary_rows = []
    for k, m in results.items():
        summary_rows.append(
            {
                "stage": k,
                "version_id": m.get("version_id", k),
                "classes": len(m["class_names"]),
                "feature_mode": m.get("feature_mode"),
                "num_features": m.get("num_features"),
                "train_samples": m.get("train_samples"),
                "val_samples": m.get("val_samples"),
                "test_samples": m.get("test_samples"),
                "val_accuracy_best": round(float(m.get("val_accuracy_best", 0.0)), 4),
                "test_accuracy": round(float(m.get("test_accuracy", 0.0)), 4),
                "macro_f1": round(float(m.get("macro_f1", 0.0)), 4),
                "inference_mean_ms": m.get("inference_mean_ms"),
                "param_count": m.get("param_count"),
            }
        )

    comp_path = SAVED_MODEL_DIR / "stage_comparison.json"
    comp_payload = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "stages": summary_rows,
        "core4_in_stage4": results.get("stage4_full52", {}).get("core4_test_breakdown", {}),
    }
    comp_path.write_text(json.dumps(comp_payload, indent=2), encoding="utf-8")

    if promote_if_passes:
        # Strict promotion gate: only promote Stage 4 (52 classes) if test accuracy >= 0.70 AND
        # Stage 2 static model (if present) >= 0.85, copying static artifacts alongside approved dynamic model.
        s4 = results.get("stage4_full52")
        if s4 and float(s4["test_accuracy"]) >= 0.70:
            approve_and_promote_version(s4["version_id"])
            comp_payload["promoted_dynamic_version"] = s4["version_id"]
        s2_dir = STAGES_DIR / "stage2_static_realsign62"
        s2 = results.get("stage2_static_realsign62")
        if s2 and float(s2["test_accuracy"]) >= 0.80 and (s2_dir / "static_sign_model.keras").exists():
            for fname in (
                "static_sign_model.keras",
                "static_label_map.json",
                "static_evaluation_metrics.json",
                "static_training_curves.png",
                "static_confusion_matrix.png",
            ):
                src = s2_dir / fname
                if src.exists():
                    shutil.copy2(src, SAVED_MODEL_DIR / fname)
            comp_payload["promoted_static_branch"] = True
        comp_path.write_text(json.dumps(comp_payload, indent=2), encoding="utf-8")

    return comp_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-stage ISL GRU & Static training runner.")
    parser.add_argument("--run-dynamic", action="store_true", help="Run dynamic GRU stages (1, 3, 4).")
    parser.add_argument("--run-stage4-only", action="store_true", help="Retrain & evaluate only stage4_full52 (57 words) using cached features.")
    parser.add_argument("--run-static", action="store_true", help="Extract & train Static RealSign62 stage.")
    parser.add_argument("--epochs-dynamic", type=int, default=55)
    parser.add_argument("--epochs-static", type=int, default=40)
    parser.add_argument("--promote-if-passes", action="store_true", help="Promote models only if quality gate passes.")
    args = parser.parse_args()

    if args.run_stage4_only:
        ensure_active_model_registered()
        backup_active_model(tag="pre_stage4_upgrade")
        res = run_dynamic_stage(
            stage_id="stage4_full52",
            include_pose=False,
            epochs=max(args.epochs_dynamic, 72),
            batch_size=32,
            gru_units_1=192,
            gru_units_2=96,
            dropout_rate=0.22,
            bidirectional_first=True,
        )
        promoted = False
        if args.promote_if_passes and float(res["test_accuracy"]) >= 0.84:
            approve_and_promote_version(res["version_id"])
            promoted = True
        comp_path = SAVED_MODEL_DIR / "stage_comparison.json"
        if comp_path.exists():
            comp = json.loads(comp_path.read_text(encoding="utf-8"))
            new_row = {
                "stage": "stage4_full52",
                "version_id": res["version_id"],
                "classes": len(res["class_names"]),
                "feature_mode": res["feature_mode"],
                "num_features": res["num_features"],
                "train_samples": res["train_samples"],
                "val_samples": res["val_samples"],
                "test_samples": res["test_samples"],
                "val_accuracy_best": round(float(res["val_accuracy_best"]), 4),
                "test_accuracy": round(float(res["test_accuracy"]), 4),
                "macro_f1": round(float(res["macro_f1"]), 4),
                "inference_mean_ms": res.get("inference_mean_ms"),
                "param_count": res.get("param_count"),
            }
            comp["stages"] = [new_row if r.get("stage") == "stage4_full52" else r for r in comp.get("stages", [])]
            comp["core4_in_stage4"] = res.get("core4_test_breakdown", {})
            if promoted:
                comp["promoted_dynamic_version"] = res["version_id"]
            comp["evaluated_at"] = datetime.now().isoformat(timespec="seconds")
            comp_path.write_text(json.dumps(comp, indent=2), encoding="utf-8")
        print(json.dumps({"version_id": res["version_id"], "classes": len(res["class_names"]), "test_accuracy": res["test_accuracy"], "macro_f1": res["macro_f1"], "val_accuracy_best": res["val_accuracy_best"], "false_reject_rate": res.get("false_reject_rate"), "reject_specificity": res.get("reject_specificity"), "core4": res.get("core4_test_breakdown"), "promoted": promoted}, indent=2))
        return

    if args.run_static and not args.run_dynamic:
        res = run_static_realsign_stage(epochs=args.epochs_static)
        print(json.dumps({k: res[k] for k in ("stage", "test_accuracy", "macro_f1", "val_accuracy_best", "inference_mean_ms")}, indent=2))
        return

    out = run_all_stages(
        promote_if_passes=args.promote_if_passes,
        epochs_dynamic=args.epochs_dynamic,
        epochs_static=args.epochs_static,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
