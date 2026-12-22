"""
Multi-architecture model training, evaluation, comparison, and governed versioning for Signa (ISL).

Supports GRU, TCN (1D-CNN), LSTM, BiGRU, and Static Posture classifiers across
single-hand (63), two-hand (126), relational two-hand (136), and multimodal (176)
schemas, with training-only augmentation, candidate staging, and backup-first promotion.

CLI usage:
    python -m model.train --architecture gru --epochs 40 --batch-size 16
    python -m model.train --compare --epochs 25 --stage-only
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import numpy as np
import tensorflow as tf

from backend.config import (
    BEST_CHECKPOINT_FILE,
    CLASS_DISTRIBUTION_FILE,
    COLLECTED_DATA_DIR,
    CONFUSION_MATRIX_FILE,
    LABEL_MAP_FILE,
    MODEL_COMPARISON_FILE,
    MODEL_FILE,
    MODEL_VERSIONS_DIR,
    PER_CLASS_REPORT_FILE,
    PROCESSED_DATA_DIR,
    SAVED_MODEL_DIR,
    SEQUENCE_LENGTH,
    TRAINING_CURVES_FILE,
    TRAINING_HISTORY_FILE,
    TRAINING_METRICS_FILE,
)
from backend.dataset_tools import create_dataset_snapshot
from backend.model_manager import (
    approve_and_promote_version,
    ensure_active_model_registered,
    save_version_snapshot,
)
from backend.prepare_dataset import (
    augment_training_sequences,
    load_prepared_splits,
    prepare_and_save_dataset,
)
from model.sequence_models import build_model, list_supported_architectures
from utils.evaluation import (
    build_per_class_breakdown,
    compute_classification_metrics,
    evaluate_by_condition,
    identify_underperforming_classes,
    measure_model_inference_latency,
    save_evaluation_artifacts,
)


def train_and_evaluate(
    collected_dir: Path = COLLECTED_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    architecture: str = "gru",
    epochs: int = 40,
    batch_size: int = 16,
    test_size: float = 0.2,
    val_size: float = 0.15,
    learning_rate: float = 1e-3,
    min_samples_per_class: int = 4,
    feature_mode: str = "auto",
    augment_train: bool = False,
    augment_multiplier: int = 2,
    promote_to_active: bool = True,
    random_state: int = 42,
    use_existing_splits: bool = False,
    saved_model_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[int, int, Dict[str, float]], None]] = None,
) -> Dict[str, Any]:
    """
    Prepare dataset splits, train the selected classifier, evaluate on the held-out test set,
    and either stage as a candidate version or promote safely after creating a backup.
    """
    arch = str(architecture or "gru").strip().lower()
    if arch not in list_supported_architectures():
        raise ValueError(f"Unsupported architecture '{architecture}'.")

    target_saved_dir = saved_model_dir or SAVED_MODEL_DIR
    target_versions_dir = target_saved_dir / "versions" if saved_model_dir else MODEL_VERSIONS_DIR

    # Always register & preserve an existing active model before training/promoting
    ensure_active_model_registered(
        saved_model_dir=target_saved_dir,
        versions_dir=target_versions_dir,
    )

    dataset_snap = (
        create_dataset_snapshot(
            collected_dir=collected_dir,
            snapshots_dir=collected_dir.parent / "snapshots",
            note=f"Pre-training snapshot ({arch}, mode={feature_mode})",
        )
        if collected_dir.exists()
        else {"dataset_version_id": "preprepared"}
    )

    splits = load_prepared_splits(processed_dir=processed_dir) if use_existing_splits else None
    if splits is None:
        summary = prepare_and_save_dataset(
            collected_dir=collected_dir,
            processed_dir=processed_dir,
            sequence_length=SEQUENCE_LENGTH,
            min_samples_per_class=min_samples_per_class,
            feature_mode=feature_mode,
            test_size=test_size,
            val_size=val_size,
            random_state=random_state,
        )
        splits = load_prepared_splits(processed_dir=processed_dir)
    else:
        summary = splits["summary"]

    assert splits is not None
    X_train_raw = splits["X_train"]
    y_train_raw = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    class_names = splits["class_names"]

    n_classes = len(class_names)
    seq_len = int(X_train_raw.shape[1])
    n_features = int(X_train_raw.shape[2])
    resolved_mode = str(
        summary.get(
            "feature_mode",
            "two_hands" if n_features == 126 else "single_hand",
        )
    )

    if augment_train and len(X_train_raw) > 0:
        X_train, y_train = augment_training_sequences(
            X_train_raw,
            y_train_raw,
            multiplier=max(2, int(augment_multiplier)),
            random_state=random_state,
        )
    else:
        X_train, y_train = X_train_raw, y_train_raw

    np.random.seed(random_state)
    tf.random.set_seed(random_state)

    model = build_model(
        architecture=arch,
        num_classes=n_classes,
        sequence_length=seq_len,
        num_features=n_features,
        learning_rate=learning_rate,
    )

    trained_ts = datetime.now()
    trained_iso = trained_ts.isoformat(timespec="seconds")
    version_id = trained_ts.strftime(f"v_%Y%m%d_%H%M%S_{arch}")

    stage_dir = target_versions_dir / version_id
    stage_dir.mkdir(parents=True, exist_ok=True)

    model_out = stage_dir / MODEL_FILE.name
    ckpt_out = stage_dir / BEST_CHECKPOINT_FILE.name
    label_map_out = stage_dir / LABEL_MAP_FILE.name
    metrics_out = stage_dir / TRAINING_METRICS_FILE.name
    history_out = stage_dir / TRAINING_HISTORY_FILE.name
    curves_out = stage_dir / TRAINING_CURVES_FILE.name
    cm_out = stage_dir / CONFUSION_MATRIX_FILE.name
    dist_out = stage_dir / CLASS_DISTRIBUTION_FILE.name
    per_class_out = stage_dir / PER_CLASS_REPORT_FILE.name
    train_cfg_out = stage_dir / "training_config.json"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_out),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
        ),
    ]

    if progress_callback is not None:
        class _ProgressCB(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                clean_logs = {k: float(v) for k, v in (logs or {}).items()}
                progress_callback(epoch + 1, epochs, clean_logs)

        callbacks.append(_ProgressCB())

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=min(batch_size, max(1, len(X_train))),
        callbacks=callbacks,
        verbose=0,
    )

    history_dict = {
        key: [float(v) for v in vals] for key, vals in history.history.items()
    }

    # Evaluate strictly on unseen held-out test split
    test_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(test_probs, axis=1)

    metrics = compute_classification_metrics(y_test, y_pred, class_names)
    latency_info = measure_model_inference_latency(model, X_test) if len(X_test) > 0 else {}
    metrics.update(latency_info)
    per_class = build_per_class_breakdown(metrics)
    weak_classes = identify_underperforming_classes(metrics)
    metrics["per_class_breakdown"] = per_class
    metrics["underperforming_classes"] = weak_classes

    test_meta_file = processed_dir / "test_metadata.json"
    if test_meta_file.exists():
        try:
            test_meta = json.loads(test_meta_file.read_text(encoding="utf-8"))
            metrics["condition_breakdown"] = evaluate_by_condition(y_test, y_pred, test_meta)
        except Exception:
            pass

    val_acc_hist = history_dict.get("val_accuracy", [])
    val_loss_hist = history_dict.get("val_loss", [])
    best_val_acc = float(max(val_acc_hist)) if val_acc_hist else 0.0
    final_val_acc = float(val_acc_hist[-1]) if val_acc_hist else 0.0

    dataset_ver_id = str(dataset_snap.get("dataset_version_id", "preprepared"))
    param_count = int(model.count_params())

    metrics.update(
        {
            "version_id": version_id,
            "architecture": arch,
            "status": "active" if promote_to_active else "candidate",
            "trained_at": trained_iso,
            "dataset_version_id": dataset_ver_id,
            "total_samples": int(summary["total_samples"]),
            "train_samples": int(len(X_train_raw)),
            "train_samples_effective": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "augment_train": bool(augment_train),
            "augment_multiplier": int(augment_multiplier) if augment_train else 1,
            "param_count": param_count,
            "val_accuracy_best": best_val_acc,
            "val_accuracy_final": final_val_acc,
            "val_loss_min": float(min(val_loss_hist)) if val_loss_hist else 0.0,
            "epochs_run": int(len(history_dict.get("loss", []))),
            "sequence_length": seq_len,
            "num_features": n_features,
            "feature_mode": resolved_mode,
            "split_strategy": summary.get("split_strategy", "stratified_random"),
        }
    )

    model.save(model_out)

    train_cfg_payload = {
        "version_id": version_id,
        "architecture": arch,
        "epochs_max": int(epochs),
        "epochs_run": int(len(history_dict.get("loss", []))),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "feature_mode": resolved_mode,
        "sequence_length": seq_len,
        "num_features": n_features,
        "augment_train": bool(augment_train),
        "augment_multiplier": int(augment_multiplier) if augment_train else 1,
        "min_samples_per_class": int(min_samples_per_class),
        "split_strategy": summary.get("split_strategy", "stratified_random"),
        "dataset_version_id": dataset_ver_id,
        "random_state": int(random_state),
    }
    train_cfg_out.write_text(json.dumps(train_cfg_payload, indent=2), encoding="utf-8")

    label_map_payload = {
        "version_id": version_id,
        "architecture": arch,
        "status": "candidate",
        "class_names": class_names,
        "index_to_label": {str(idx): name for idx, name in enumerate(class_names)},
        "label_to_index": {name: int(idx) for idx, name in enumerate(class_names)},
        "sequence_length": seq_len,
        "num_features": n_features,
        "feature_mode": resolved_mode,
        "dataset_version_id": dataset_ver_id,
        "trained_at": trained_iso,
    }
    label_map_out.write_text(json.dumps(label_map_payload, indent=2), encoding="utf-8")

    save_evaluation_artifacts(
        metrics=metrics,
        history_dict=history_dict,
        metrics_path=metrics_out,
        history_path=history_out,
        curves_path=curves_out,
        cm_path=cm_out,
        class_counts=summary.get("samples_per_class"),
        dist_path=dist_out,
    )
    per_class_out.write_text(
        json.dumps(
            {
                "per_class_breakdown": per_class,
                "underperforming_classes": weak_classes,
                "condition_breakdown": metrics.get("condition_breakdown", {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if promote_to_active:
        approve_and_promote_version(
            version_id=version_id,
            saved_model_dir=target_saved_dir,
            versions_dir=target_versions_dir,
            backups_dir=target_saved_dir / "backups",
        )
        metrics["status"] = "active"
        active_model_out = target_saved_dir / MODEL_FILE.name
        active_label_out = target_saved_dir / LABEL_MAP_FILE.name
    else:
        save_version_snapshot(
            version_id=version_id,
            saved_model_dir=target_saved_dir,
            versions_dir=target_versions_dir,
            source_dir=stage_dir,
            status="candidate",
        )
        active_model_out = model_out
        active_label_out = label_map_out

    return {
        "version_id": version_id,
        "architecture": arch,
        "status": metrics["status"],
        "version_dir": str(stage_dir),
        "model_path": str(active_model_out),
        "checkpoint_path": str(ckpt_out),
        "label_map_path": str(active_label_out),
        "metrics": metrics,
        "history": history_dict,
        "training_config": train_cfg_payload,
    }


def compare_architectures(
    architectures: Iterable[str] = ("gru", "tcn", "lstm", "static_mlp"),
    collected_dir: Path = COLLECTED_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    epochs: int = 25,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    min_samples_per_class: int = 4,
    feature_mode: str = "auto",
    augment_train: bool = False,
    augment_multiplier: int = 2,
    random_state: int = 42,
    saved_model_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Train and evaluate multiple sequence/static architectures on the IDENTICAL deterministic
    split as candidate snapshots (never overwriting the live production model automatically).
    """
    arch_list = [a.strip().lower() for a in architectures if a.strip().lower() in list_supported_architectures()]
    if not arch_list:
        raise ValueError("At least one valid architecture is required for comparison.")

    # Prepare shared split once
    prepare_summary = prepare_and_save_dataset(
        collected_dir=collected_dir,
        processed_dir=processed_dir,
        sequence_length=SEQUENCE_LENGTH,
        min_samples_per_class=min_samples_per_class,
        feature_mode=feature_mode,
        random_state=random_state,
    )

    rows: List[Dict[str, Any]] = []
    for arch in arch_list:
        res = train_and_evaluate(
            collected_dir=collected_dir,
            processed_dir=processed_dir,
            architecture=arch,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            min_samples_per_class=min_samples_per_class,
            feature_mode=feature_mode,
            augment_train=augment_train,
            augment_multiplier=augment_multiplier,
            promote_to_active=False,
            random_state=random_state,
            use_existing_splits=True,
            saved_model_dir=saved_model_dir,
        )
        m = res["metrics"]
        model_kb = round(Path(res["model_path"]).stat().st_size / 1024.0, 1)
        rows.append(
            {
                "version_id": res["version_id"],
                "architecture": arch,
                "status": res["status"],
                "test_accuracy": round(float(m["test_accuracy"]), 4),
                "macro_f1": round(float(m["macro_f1"]), 4),
                "val_accuracy_best": round(float(m["val_accuracy_best"]), 4),
                "inference_mean_ms": m.get("inference_mean_ms"),
                "inference_p95_ms": m.get("inference_p95_ms"),
                "param_count": m.get("param_count"),
                "model_size_kb": model_kb,
                "epochs_run": m.get("epochs_run"),
            }
        )

    rows.sort(
        key=lambda r: (
            r["macro_f1"],
            r["test_accuracy"],
            -(r["inference_mean_ms"] or 999.0),
        ),
        reverse=True,
    )
    target_saved = saved_model_dir or SAVED_MODEL_DIR
    comp_out = target_saved / MODEL_COMPARISON_FILE.name
    comp_payload = {
        "compared_at": datetime.now().isoformat(timespec="seconds"),
        "feature_mode": prepare_summary.get("feature_mode"),
        "split_strategy": prepare_summary.get("split_strategy"),
        "total_samples": prepare_summary.get("total_samples"),
        "test_samples": prepare_summary.get("test_samples"),
        "augment_train": bool(augment_train),
        "results": rows,
        "recommended_version_id": rows[0]["version_id"] if rows else None,
        "recommended_architecture": rows[0]["architecture"] if rows else None,
    }
    comp_out.parent.mkdir(parents=True, exist_ok=True)
    comp_out.write_text(json.dumps(comp_payload, indent=2), encoding="utf-8")
    return comp_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & compare Signa ISL gesture models.")
    parser.add_argument(
        "--architecture",
        type=str,
        default="gru",
        choices=list_supported_architectures(),
        help="Model architecture to train.",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument(
        "--min-samples",
        type=int,
        default=4,
        help="Minimum recorded sequences required per gesture class.",
    )
    parser.add_argument(
        "--feature-mode",
        type=str,
        default="auto",
        choices=["auto", "single_hand", "two_hands", "two_hands_rel", "multimodal"],
        help="Feature schema ('auto', 'single_hand', 'two_hands', 'two_hands_rel', 'multimodal').",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply controlled spatial/temporal augmentation to X_train only.",
    )
    parser.add_argument(
        "--stage-only",
        action="store_true",
        help="Stage trained model as a candidate version without promoting to active model/saved_model/.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Train & compare GRU, TCN, LSTM, and Static MLP on the same held-out test split.",
    )
    parser.add_argument(
        "--use-prepared",
        action="store_true",
        help="Use existing dataset/processed splits instead of re-preparing collected data.",
    )
    args = parser.parse_args()

    if args.compare:
        comp = compare_architectures(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            min_samples_per_class=args.min_samples,
            feature_mode=args.feature_mode,
            augment_train=args.augment,
        )
        print(json.dumps(comp, indent=2))
        return

    print(
        f"Training Signa ISL '{args.architecture.upper()}' classifier "
        f"(sequence_length={SEQUENCE_LENGTH}, mode={args.feature_mode}, augment={args.augment})"
    )
    result = train_and_evaluate(
        architecture=args.architecture,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        min_samples_per_class=args.min_samples,
        feature_mode=args.feature_mode,
        augment_train=args.augment,
        promote_to_active=not args.stage_only,
        use_existing_splits=args.use_prepared,
    )
    metrics = result["metrics"]
    print(f"Model Version         : {result['version_id']} ({result['status']})")
    print(f"Model saved to        : {result['model_path']}")
    print(f"Feature schema        : {metrics['feature_mode']} ({metrics['num_features']} features)")
    print(f"Classes ({len(metrics['class_names'])})        : {metrics['class_names']}")
    print(f"Best Val Accuracy     : {metrics['val_accuracy_best'] * 100:.2f}%")
    print(f"Held-Out Test Accuracy: {metrics['test_accuracy'] * 100:.2f}%")
    print(f"Macro F1-Score        : {metrics['macro_f1']:.4f}")
    print(f"Inference Latency     : {metrics.get('inference_mean_ms', '—')} ms/seq")
    print("\nClassification Report:\n" + metrics["classification_report_text"])


if __name__ == "__main__":
    main()
