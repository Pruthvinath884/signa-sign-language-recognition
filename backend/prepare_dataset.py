"""
Dataset validation, consistent normalization, label encoding, and signer/session-aware splitting.

Supports both single-hand (30, 63) and two-hand (30, 126) gesture sequences,
prevents data leakage across recording sessions or signers when multiple sessions exist,
and saves processed splits under dataset/processed/.

CLI usage:
    python -m backend.prepare_dataset
    python -m backend.prepare_dataset --feature-mode two_hands
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from backend.config import (
    COLLECTED_DATA_DIR,
    COORDS_PER_LANDMARK,
    DATASET_STATS_FILE,
    FEATURE_MODES,
    LABEL_ENCODER_FILE,
    MULTIMODAL_FEATURES,
    NUM_FEATURES,
    NUM_HAND_LANDMARKS,
    PROCESSED_DATA_DIR,
    SEQUENCE_LENGTH,
    TWO_HAND_FEATURES,
    TWO_HAND_REL_FEATURES,
)
from backend.preprocessing import preprocess_sequence, resample_sequence_length


def _extract_group_key(file_path: Path, label: str) -> str:
    """
    Build a group key `label::signer::session_id` from sidecar JSON metadata or filename
    so samples from the same recording session/signer never leak across train & test splits.
    """
    meta_path = file_path.with_suffix(".json")
    signer = "default"
    session_id = None

    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("signer"):
                signer = str(meta["signer"]).strip()
            if meta.get("session_id"):
                session_id = str(meta["session_id"]).strip()
        except Exception:
            pass

    if not session_id:
        stem = file_path.stem
        session_id = stem.split("_seq_")[0] if "_seq_" in stem else f"single_{stem}"

    return f"{label}::{signer}::{session_id}"


def _is_valid_sequence(arr: np.ndarray) -> bool:
    """Validate finite numeric values and non-empty hand landmark frames."""
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return False

    if arr.ndim == 4 and arr.shape[1:] == (2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        frame_norms = np.max(np.abs(arr), axis=(1, 2, 3))
        return float(np.mean(frame_norms > 1e-7)) >= 0.75

    if arr.ndim == 3 and arr.shape[1:] == (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        frame_norms = np.max(np.abs(arr), axis=(1, 2))
        return float(np.mean(frame_norms > 1e-7)) >= 0.75

    if arr.ndim == 2 and arr.shape[1] in (
        NUM_FEATURES,
        TWO_HAND_FEATURES,
        TWO_HAND_REL_FEATURES,
        MULTIMODAL_FEATURES,
    ):
        frame_norms = np.max(np.abs(arr), axis=1)
        return float(np.mean(frame_norms > 1e-7)) >= 0.75

    return False


def detect_required_feature_mode(collected_dir: Path = COLLECTED_DATA_DIR) -> str:
    """
    Inspect collected samples and return:
      - 'multimodal' if any *_mm.npz pose/face sidecar exists
      - 'two_hands' if any 2-hand sequence exists
      - 'single_hand' otherwise (backward-compatible 63-D baseline)
    """
    if not collected_dir.exists():
        return "single_hand"
    if any(collected_dir.glob("*/*_mm.npz")):
        return "multimodal"
    for label_dir in sorted(collected_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        for f in label_dir.glob("*.npy"):
            try:
                arr = np.load(f, mmap_mode="r")
                if arr.ndim == 4 or (
                    arr.ndim == 2
                    and arr.shape[1] in (TWO_HAND_FEATURES, TWO_HAND_REL_FEATURES, MULTIMODAL_FEATURES)
                ):
                    return "two_hands"
            except Exception:
                continue
    return "single_hand"


def load_and_preprocess_collected_dataset(
    collected_dir: Path = COLLECTED_DATA_DIR,
    sequence_length: int = SEQUENCE_LENGTH,
    min_samples_per_class: int = 4,
    feature_mode: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """
    Load collected sequences, validate against corruption/missing landmarks,
    apply canonical preprocessing, and return (X, y, groups, class_names, report).
    """
    collected_dir.mkdir(parents=True, exist_ok=True)
    resolved_mode = (
        detect_required_feature_mode(collected_dir)
        if feature_mode == "auto"
        else feature_mode
    )
    if resolved_mode not in FEATURE_MODES:
        raise ValueError(f"Invalid feature_mode '{resolved_mode}'.")
    target_features = FEATURE_MODES[resolved_mode]

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    groups: List[str] = []
    sample_metadata: List[Dict[str, Any]] = []
    class_names: List[str] = []
    skipped_files: List[str] = []

    candidate_dirs = [d for d in sorted(collected_dir.iterdir()) if d.is_dir()]
    valid_class_entries: List[Tuple[str, List[Tuple[np.ndarray, str, Dict[str, Any]]]]] = []

    for label_dir in candidate_dirs:
        npy_files = sorted(label_dir.glob("*.npy"))
        valid_samples_for_label: List[Tuple[np.ndarray, str, Dict[str, Any]]] = []

        for file_path in npy_files:
            try:
                raw_arr = np.load(file_path).astype(np.float32)
            except Exception:
                skipped_files.append(f"{file_path.name} (unreadable)")
                continue

            if not _is_valid_sequence(raw_arr):
                skipped_files.append(f"{file_path.name} (invalid shape or empty landmarks)")
                continue

            pose_seq = None
            face_seq = None
            if resolved_mode == "multimodal":
                mm_file = file_path.with_name(f"{file_path.stem}_mm.npz")
                if mm_file.exists():
                    try:
                        with np.load(mm_file) as mm_npz:
                            pose_seq = mm_npz["pose"] if "pose" in mm_npz else None
                            face_seq = mm_npz["face"] if "face" in mm_npz else None
                    except Exception:
                        pose_seq, face_seq = None, None

            try:
                already_norm = raw_arr.ndim == 2 and raw_arr.shape[1] in (
                    NUM_FEATURES,
                    TWO_HAND_FEATURES,
                    TWO_HAND_REL_FEATURES,
                    MULTIMODAL_FEATURES,
                )
                processed = preprocess_sequence(
                    raw_arr,
                    expected_length=sequence_length,
                    feature_mode=resolved_mode,
                    is_already_normalized=already_norm,
                    pose_sequence=pose_seq,
                    face_sequence=face_seq,
                )
            except Exception as exc:
                skipped_files.append(f"{file_path.name} ({exc})")
                continue

            meta_payload: Dict[str, Any] = {"file": file_path.name, "label": label_dir.name}
            meta_file = file_path.with_suffix(".json")
            if meta_file.exists():
                try:
                    loaded_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(loaded_meta, dict):
                        meta_payload.update(loaded_meta)
                except Exception:
                    pass

            group_key = _extract_group_key(file_path, label_dir.name)
            valid_samples_for_label.append((processed, group_key, meta_payload))

        if len(valid_samples_for_label) >= min_samples_per_class:
            valid_class_entries.append((label_dir.name, valid_samples_for_label))

    for class_idx, (label, entries) in enumerate(valid_class_entries):
        class_names.append(label)
        for seq_arr, group_key, meta_payload in entries:
            X_list.append(seq_arr)
            y_list.append(class_idx)
            groups.append(group_key)
            sample_metadata.append(meta_payload)

    if not X_list:
        return (
            np.empty((0, sequence_length, target_features), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=object),
            [],
            {"skipped_files": skipped_files, "feature_mode": resolved_mode, "sample_metadata": []},
        )

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    groups_arr = np.asarray(groups, dtype=object)
    return (
        X,
        y,
        groups_arr,
        class_names,
        {
            "skipped_files": skipped_files,
            "feature_mode": resolved_mode,
            "sample_metadata": sample_metadata,
        },
    )


def augment_training_sequences(
    X_train: np.ndarray,
    y_train: np.ndarray,
    multiplier: int = 2,
    jitter_std: float = 0.012,
    scale_range: Tuple[float, float] = (0.94, 1.06),
    time_stretch_range: Tuple[float, float] = (0.88, 1.12),
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply controlled spatial/temporal landmark augmentation STRICTLY to `X_train`
    after dataset splitting (never touches validation, test, or raw files on disk).
    Zeroed missing-hand entries stay zeroed cleanly.
    """
    if len(X_train) == 0 or multiplier <= 1:
        return X_train, y_train

    rng = np.random.RandomState(random_state)
    aug_X = [X_train.astype(np.float32)]
    aug_y = [y_train.astype(np.int64)]
    target_t = int(X_train.shape[1])

    for _ in range(multiplier - 1):
        syn_list: List[np.ndarray] = []
        for seq in X_train:
            active_mask = np.abs(seq) > 1e-6
            stretch = float(rng.uniform(time_stretch_range[0], time_stretch_range[1]))
            warped_len = max(8, int(round(target_t * stretch)))
            resampled = resample_sequence_length(seq, warped_len)
            back_to_t = resample_sequence_length(resampled, target_t)

            scale = float(rng.uniform(scale_range[0], scale_range[1]))
            noise = rng.normal(0.0, jitter_std, size=back_to_t.shape).astype(np.float32)
            out_seq = np.where(np.abs(back_to_t) > 1e-6, back_to_t * scale + noise, 0.0)
            # Preserve exact zero activity masks on originally empty regions
            if active_mask.shape == out_seq.shape:
                out_seq = np.where(active_mask, out_seq, 0.0)
            syn_list.append(out_seq.astype(np.float32))
        aug_X.append(np.stack(syn_list, axis=0))
        aug_y.append(y_train.astype(np.int64))

    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def _split_dataset_indices(
    y: np.ndarray,
    groups: np.ndarray,
    class_names: List[str],
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Compute (train_idx, val_idx, test_idx, split_strategy) preventing recording-session
    or signer leakage whenever every class has >= 3 distinct sessions.
    """
    n_classes = len(class_names)
    rng = np.random.RandomState(random_state)
    per_class_sessions: Dict[int, List[str]] = {}
    class_has_multiple_sessions = True

    for idx in range(n_classes):
        cls_groups = sorted(set(groups[y == idx].tolist()))
        if len(cls_groups) < 3:
            class_has_multiple_sessions = False
            break
        per_class_sessions[idx] = cls_groups

    if class_has_multiple_sessions:
        train_indices: List[int] = []
        val_indices: List[int] = []
        test_indices: List[int] = []

        for idx in range(n_classes):
            sess_list = list(per_class_sessions[idx])
            rng.shuffle(sess_list)
            n_sess = len(sess_list)

            n_test = max(1, int(round(n_sess * test_size)))
            n_val = max(1, int(round(n_sess * val_size)))
            if n_test + n_val >= n_sess:
                n_test = 1
                n_val = 1

            test_sess = set(sess_list[:n_test])
            val_sess = set(sess_list[n_test : n_test + n_val])
            train_sess = set(sess_list[n_test + n_val :])

            cls_mask = np.where(y == idx)[0]
            for sample_idx in cls_mask:
                g = str(groups[sample_idx])
                if g in test_sess:
                    test_indices.append(int(sample_idx))
                elif g in val_sess:
                    val_indices.append(int(sample_idx))
                elif g in train_sess:
                    train_indices.append(int(sample_idx))

        if train_indices and val_indices and test_indices:
            return (
                np.asarray(train_indices, dtype=np.int64),
                np.asarray(val_indices, dtype=np.int64),
                np.asarray(test_indices, dtype=np.int64),
                "session_grouped",
            )

    all_idx = np.arange(len(y), dtype=np.int64)
    test_count = int(np.ceil(len(all_idx) * test_size))
    use_stratify_test = test_count >= n_classes and int(np.min(np.bincount(y))) >= 2
    tv_idx, test_idx = train_test_split(
        all_idx,
        test_size=test_size,
        random_state=random_state,
        stratify=y if use_stratify_test else None,
    )

    val_fraction = val_size / max(1e-6, (1.0 - test_size))
    val_count = int(np.ceil(len(tv_idx) * val_fraction))
    y_tv = y[tv_idx]
    min_tv_count = int(np.min(np.bincount(y_tv))) if len(y_tv) else 0
    use_stratify_val = val_count >= n_classes and min_tv_count >= 2
    train_idx, val_idx = train_test_split(
        tv_idx,
        test_size=val_fraction,
        random_state=random_state,
        stratify=y_tv if use_stratify_val else None,
    )
    return train_idx, val_idx, test_idx, "stratified_random"


def _split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    class_names: List[str],
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str
]:
    """Split dataset into train/validation/test arrays with leakage prevention."""
    train_idx, val_idx, test_idx, strategy = _split_dataset_indices(
        y,
        groups,
        class_names,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )
    return (
        X[train_idx],
        y[train_idx],
        X[val_idx],
        y[val_idx],
        X[test_idx],
        y[test_idx],
        strategy,
    )


def prepare_and_save_dataset(
    collected_dir: Path = COLLECTED_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    sequence_length: int = SEQUENCE_LENGTH,
    min_samples_per_class: int = 4,
    feature_mode: str = "auto",
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Validate, normalize, encode, split, and save the processed dataset to dataset/processed/.
    """
    X, y, groups, class_names, load_report = load_and_preprocess_collected_dataset(
        collected_dir=collected_dir,
        sequence_length=sequence_length,
        min_samples_per_class=min_samples_per_class,
        feature_mode=feature_mode,
    )

    if len(class_names) < 2:
        raise ValueError(
            f"At least 2 gesture classes with >= {min_samples_per_class} valid samples each are required. "
            f"Found {len(class_names)} qualifying class(es) in '{collected_dir}'."
        )

    resolved_mode = str(load_report.get("feature_mode", "single_hand"))
    n_features = int(X.shape[2])

    train_idx, val_idx, test_idx, split_strategy = _split_dataset_indices(
        y,
        groups,
        class_names,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    processed_dir.mkdir(parents=True, exist_ok=True)
    np.save(processed_dir / "X_train.npy", X_train)
    np.save(processed_dir / "y_train.npy", y_train)
    np.save(processed_dir / "X_val.npy", X_val)
    np.save(processed_dir / "y_val.npy", y_val)
    np.save(processed_dir / "X_test.npy", X_test)
    np.save(processed_dir / "y_test.npy", y_test)

    all_meta = load_report.get("sample_metadata", [])
    test_metadata = [all_meta[int(i)] for i in test_idx if int(i) < len(all_meta)]
    (processed_dir / "test_metadata.json").write_text(
        json.dumps(test_metadata, indent=2), encoding="utf-8"
    )

    encoder_payload = {
        "class_names": class_names,
        "feature_mode": resolved_mode,
        "num_features": n_features,
        "sequence_length": int(sequence_length),
        "label_to_index": {name: int(idx) for idx, name in enumerate(class_names)},
        "index_to_label": {str(idx): name for idx, name in enumerate(class_names)},
    }
    (processed_dir / LABEL_ENCODER_FILE.name).write_text(
        json.dumps(encoder_payload, indent=2), encoding="utf-8"
    )

    per_class = {label: int(np.sum(y == idx)) for idx, label in enumerate(class_names)}
    summary = {
        "prepared_at": datetime.now().isoformat(timespec="seconds"),
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "sequence_length": int(sequence_length),
        "num_features": n_features,
        "feature_mode": resolved_mode,
        "sample_shape": [int(sequence_length), n_features],
        "num_classes": int(len(class_names)),
        "class_names": class_names,
        "samples_per_class": per_class,
        "unique_sessions": int(len(set(groups.tolist()))),
        "split_strategy": split_strategy,
        "skipped_files": load_report.get("skipped_files", []),
    }
    (processed_dir / DATASET_STATS_FILE.name).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_prepared_splits(
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Optional[Dict[str, Any]]:
    """Load pre-prepared dataset splits from dataset/processed/ if all files exist."""
    required = [
        "X_train.npy",
        "y_train.npy",
        "X_val.npy",
        "y_val.npy",
        "X_test.npy",
        "y_test.npy",
        LABEL_ENCODER_FILE.name,
        DATASET_STATS_FILE.name,
    ]
    if not all((processed_dir / name).exists() for name in required):
        return None

    encoder = json.loads((processed_dir / LABEL_ENCODER_FILE.name).read_text(encoding="utf-8"))
    summary = json.loads((processed_dir / DATASET_STATS_FILE.name).read_text(encoding="utf-8"))
    return {
        "X_train": np.load(processed_dir / "X_train.npy").astype(np.float32),
        "y_train": np.load(processed_dir / "y_train.npy").astype(np.int64),
        "X_val": np.load(processed_dir / "X_val.npy").astype(np.float32),
        "y_val": np.load(processed_dir / "y_val.npy").astype(np.int64),
        "X_test": np.load(processed_dir / "X_test.npy").astype(np.float32),
        "y_test": np.load(processed_dir / "y_test.npy").astype(np.int64),
        "class_names": encoder["class_names"],
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate, normalize, and split collected ISL gesture sequences."
    )
    parser.add_argument("--min-samples", type=int, default=4, help="Minimum samples per class.")
    parser.add_argument(
        "--feature-mode",
        type=str,
        default="auto",
        choices=["auto", "single_hand", "two_hands", "two_hands_rel", "multimodal"],
        help="Landmark feature schema ('auto', 'single_hand' [63], 'two_hands' [126], 'two_hands_rel' [136], or 'multimodal' [176]).",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction.")
    parser.add_argument("--val-size", type=float, default=0.15, help="Validation split fraction.")
    args = parser.parse_args()

    summary = prepare_and_save_dataset(
        min_samples_per_class=args.min_samples,
        feature_mode=args.feature_mode,
        test_size=args.test_size,
        val_size=args.val_size,
    )
    print(f"Prepared dataset saved to: {PROCESSED_DATA_DIR}")
    print(f"Feature mode: {summary['feature_mode']} | Sample shape: {tuple(summary['sample_shape'])}")
    print(f"Classes ({summary['num_classes']}): {summary['class_names']}")
    print(
        f"Splits -> Train: {summary['train_samples']} | "
        f"Val: {summary['val_samples']} | Test: {summary['test_samples']} "
        f"(strategy: {summary['split_strategy']})"
    )
    if summary["skipped_files"]:
        print(f"Skipped invalid files: {len(summary['skipped_files'])}")


if __name__ == "__main__":
    main()
