"""
Model evaluation and visualization utilities using Scikit-learn and Matplotlib.

Computes Accuracy, Precision, Recall, F1-score, Classification Report, and
Confusion Matrix strictly from real model predictions on held-out test data.

CLI usage:
    python -m utils.evaluation
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from backend.config import (
    CLASS_DISTRIBUTION_FILE,
    CONFUSION_MATRIX_FILE,
    LABEL_MAP_FILE,
    MODEL_FILE,
    PER_CLASS_REPORT_FILE,
    PROCESSED_DATA_DIR,
    TRAINING_CURVES_FILE,
    TRAINING_HISTORY_FILE,
    TRAINING_METRICS_FILE,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """
    Compute real evaluation metrics on a held-out test split using Scikit-learn.
    """
    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))

    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "test_accuracy": acc,
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_prec),
        "weighted_recall": float(weighted_rec),
        "weighted_f1": float(weighted_f1),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }


def build_per_class_breakdown(
    metrics: Dict[str, Any],
    f1_threshold: float = 0.80,
    min_support: int = 3,
) -> List[Dict[str, Any]]:
    """Return structured per-class metrics with clear sample-collection diagnostics."""
    report = metrics.get("classification_report", {}) or {}
    rows: List[Dict[str, Any]] = []
    for cls in metrics.get("class_names", []):
        entry = report.get(cls, {}) or {}
        prec = float(entry.get("precision", 0.0))
        rec = float(entry.get("recall", 0.0))
        f1 = float(entry.get("f1-score", 0.0))
        support = int(entry.get("support", 0))
        if support < min_support:
            status = "Low Test Support"
            recommendation = f"Collect more multi-session samples so test split has >= {min_support} clips."
        elif f1 < f1_threshold:
            status = "Needs More Data"
            recommendation = "Add samples across varied lighting, angles, and signers; check class confusion."
        else:
            status = "Strong"
            recommendation = "Continue expanding cross-signer coverage."
        rows.append(
            {
                "class": cls,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "support": support,
                "status": status,
                "recommendation": recommendation,
            }
        )
    return rows


def identify_underperforming_classes(
    metrics: Dict[str, Any],
    f1_threshold: float = 0.80,
    min_support: int = 3,
) -> List[Dict[str, Any]]:
    """Return classes whose test F1 < threshold or whose held-out support is below min_support."""
    return [
        row
        for row in build_per_class_breakdown(metrics, f1_threshold=f1_threshold, min_support=min_support)
        if row["f1_score"] < f1_threshold or row["support"] < min_support
    ]


def evaluate_by_condition(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_metadata: Optional[List[Dict[str, Any]]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Break down held-out test accuracy across signer, lighting, hand_mode, and source."""
    if not test_metadata or len(test_metadata) != len(y_true):
        return {}

    breakdown: Dict[str, List[Dict[str, Any]]] = {}
    for field in ("signer", "lighting", "hand_mode", "background", "source"):
        grouped: Dict[str, List[bool]] = {}
        for idx, meta in enumerate(test_metadata):
            val = str(meta.get(field) or "unspecified").strip() or "unspecified"
            grouped.setdefault(val, []).append(bool(y_true[idx] == y_pred[idx]))
        rows = []
        for val, hits in sorted(grouped.items()):
            rows.append(
                {
                    "value": val,
                    "samples": len(hits),
                    "accuracy": round(float(sum(hits) / max(1, len(hits))), 4),
                }
            )
        breakdown[field] = rows
    return breakdown


def measure_model_inference_latency(
    model: Any,
    sample_batch: np.ndarray,
    runs: int = 25,
) -> Dict[str, float]:
    """
    Measure real single-sequence CPU inference latency using a compiled @tf.function
    signature (matching production SignRecognizer execution).
    """
    import tensorflow as tf

    single = tf.convert_to_tensor(np.asarray(sample_batch[:1], dtype=np.float32))
    seq_len = int(single.shape[1])
    n_feat = int(single.shape[2])

    @tf.function(
        input_signature=[tf.TensorSpec(shape=(1, seq_len, n_feat), dtype=tf.float32)],
        autograph=False,
    )
    def _compiled(x: tf.Tensor) -> tf.Tensor:
        return model(x, training=False)

    # Warmup graph tracing once before timing
    _ = _compiled(single).numpy()
    timings_ms: List[float] = []
    for _ in range(max(10, runs)):
        t0 = time.perf_counter()
        _ = _compiled(single).numpy()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "inference_mean_ms": round(float(np.mean(arr)), 3),
        "inference_p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def plot_training_curves(
    history_dict: Dict[str, List[float]],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot training and validation accuracy/loss curves in clean light styling."""
    plt.rcParams.update({"figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=140)

    epochs = range(1, len(history_dict.get("loss", [])) + 1)

    ax_acc = axes[0]
    if "accuracy" in history_dict:
        ax_acc.plot(epochs, history_dict["accuracy"], color="#0284C7", lw=2.2, label="Train Accuracy")
    if "val_accuracy" in history_dict:
        ax_acc.plot(epochs, history_dict["val_accuracy"], color="#0D9488", lw=2.2, linestyle="--", label="Validation Accuracy")
    ax_acc.set_title("Training & Validation Accuracy", fontsize=11, fontweight="bold", color="#0F172A")
    ax_acc.set_xlabel("Epoch", color="#334155")
    ax_acc.set_ylabel("Accuracy", color="#334155")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
    ax_acc.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")

    ax_loss = axes[1]
    if "loss" in history_dict:
        ax_loss.plot(epochs, history_dict["loss"], color="#0284C7", lw=2.2, label="Train Loss")
    if "val_loss" in history_dict:
        ax_loss.plot(epochs, history_dict["val_loss"], color="#0D9488", lw=2.2, linestyle="--", label="Validation Loss")
    ax_loss.set_title("Training & Validation Loss", fontsize=11, fontweight="bold", color="#0F172A")
    ax_loss.set_xlabel("Epoch", color="#334155")
    ax_loss.set_ylabel("Loss", color="#334155")
    ax_loss.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
    ax_loss.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")

    fig.tight_layout(pad=1.5)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot a confusion matrix heatmap in clean cyan/teal tones."""
    cm = np.asarray(cm)
    size = max(5.5, min(10.0, 0.7 * len(class_names) + 2.5))
    fig, ax = plt.subplots(figsize=(size, size * 0.85), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.YlGnBu)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8, colors="#334155")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9, color="#0F172A")
    ax.set_yticklabels(class_names, fontsize=9, color="#0F172A")
    ax.set_ylabel("True Gesture", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Predicted Gesture", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title("Test Split Confusion Matrix", fontsize=11.5, fontweight="bold", color="#0F172A")

    thresh = cm.max() / 2.0 if cm.size > 0 and cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="#FFFFFF" if cm[i, j] > thresh else "#0F172A",
            )

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
    return fig


def plot_class_distribution(
    counts: Dict[str, int],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot collected gesture sample counts per class."""
    labels = list(counts.keys())
    values = [counts[k] for k in labels]

    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    colors = ["#0284C7" if idx % 2 == 0 else "#0D9488" for idx in range(len(labels))]
    bars = ax.bar(labels, values, color=colors, edgecolor="#E2E8F0", width=0.58)
    ax.set_title("Gesture Dataset Class Distribution", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Recorded Sequences", color="#334155")
    ax.tick_params(axis="x", rotation=25, labelsize=9, colors="#0F172A")
    ax.grid(axis="y", linestyle=":", alpha=0.55, color="#CBD5E1")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.25,
            str(val),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="600",
            color="#0F172A",
        )

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=140, bbox_inches="tight", facecolor="#FFFFFF")
    return fig


def save_evaluation_artifacts(
    metrics: Dict[str, Any],
    history_dict: Dict[str, List[float]],
    metrics_path: Path = TRAINING_METRICS_FILE,
    history_path: Path = TRAINING_HISTORY_FILE,
    curves_path: Path = TRAINING_CURVES_FILE,
    cm_path: Path = CONFUSION_MATRIX_FILE,
    class_counts: Optional[Dict[str, int]] = None,
    dist_path: Path = CLASS_DISTRIBUTION_FILE,
) -> Tuple[Path, Path]:
    """Persist evaluation metrics JSON, training history JSON, and Matplotlib charts."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    history_path.write_text(json.dumps(history_dict, indent=2), encoding="utf-8")

    fig_curves = plot_training_curves(history_dict, save_path=curves_path)
    plt.close(fig_curves)

    cm = np.asarray(metrics["confusion_matrix"])
    fig_cm = plot_confusion_matrix(cm, metrics["class_names"], save_path=cm_path)
    plt.close(fig_cm)

    if class_counts:
        fig_dist = plot_class_distribution(class_counts, save_path=dist_path)
        plt.close(fig_dist)

    return curves_path, cm_path


def evaluate_saved_model(
    model_path: Path = MODEL_FILE,
    label_map_path: Path = LABEL_MAP_FILE,
    processed_dir: Path = PROCESSED_DATA_DIR,
    cm_path: Path = CONFUSION_MATRIX_FILE,
    metrics_path: Path = TRAINING_METRICS_FILE,
    per_class_report_path: Path = PER_CLASS_REPORT_FILE,
) -> Dict[str, Any]:
    """
    Evaluate an already-trained model on the saved processed test split, including
    per-class diagnostics, condition breakdown, and real CPU inference latency.
    """
    if not model_path.exists() or not label_map_path.exists():
        raise FileNotFoundError(
            "No trained model found in model/saved_model/. Run `python -m model.train` first."
        )
    x_test_file = processed_dir / "X_test.npy"
    y_test_file = processed_dir / "y_test.npy"
    if not x_test_file.exists() or not y_test_file.exists():
        raise FileNotFoundError(
            "No processed test split found in dataset/processed/. Run `python -m backend.prepare_dataset` first."
        )

    import tensorflow as tf

    label_data = json.loads(label_map_path.read_text(encoding="utf-8"))
    class_names = label_data["class_names"]

    model = tf.keras.models.load_model(model_path)
    X_test = np.load(x_test_file).astype(np.float32)
    y_test = np.load(y_test_file).astype(np.int64)

    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    metrics = compute_classification_metrics(y_test, y_pred, class_names)
    latency = measure_model_inference_latency(model, X_test) if len(X_test) > 0 else {}
    metrics.update(latency)

    per_class = build_per_class_breakdown(metrics)
    weak = identify_underperforming_classes(metrics)
    metrics["per_class_breakdown"] = per_class
    metrics["underperforming_classes"] = weak

    test_meta_file = processed_dir / "test_metadata.json"
    if test_meta_file.exists():
        try:
            test_meta = json.loads(test_meta_file.read_text(encoding="utf-8"))
            metrics["condition_breakdown"] = evaluate_by_condition(y_test, y_pred, test_meta)
        except Exception:
            pass

    # Preserve existing metadata if metrics file exists
    if metrics_path.exists():
        try:
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
            for key in (
                "version_id",
                "architecture",
                "feature_mode",
                "trained_at",
                "total_samples",
                "train_samples",
                "val_samples",
                "test_samples",
                "val_accuracy_best",
                "val_accuracy_final",
                "val_loss_min",
                "epochs_run",
                "sequence_length",
                "num_features",
                "split_strategy",
                "dataset_version_id",
            ):
                if key in existing:
                    metrics[key] = existing[key]
        except Exception:
            pass

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    per_class_report_path.write_text(
        json.dumps(
            {
                "per_class_breakdown": per_class,
                "underperforming_classes": weak,
                "condition_breakdown": metrics.get("condition_breakdown", {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    fig_cm = plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]), class_names, save_path=cm_path)
    plt.close(fig_cm)
    return metrics


def main() -> None:
    metrics = evaluate_saved_model()
    print("=== Signa GRU Model Evaluation (Held-out Test Split) ===")
    print(f"Accuracy         : {metrics['test_accuracy'] * 100:.2f}%")
    print(f"Macro Precision  : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall     : {metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score   : {metrics['macro_f1']:.4f}")
    print("\nClassification Report:\n" + metrics["classification_report_text"])
    print(f"Updated confusion matrix saved to: {CONFUSION_MATRIX_FILE}")


if __name__ == "__main__":
    main()
