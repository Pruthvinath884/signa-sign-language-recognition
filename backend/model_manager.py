"""
Model version management, artifact inspection, and active model switching for Signa.

Preserves trained models under model/saved_model/versions/<version_id>/ while
keeping model/saved_model/ synchronized with the currently active model.
"""

from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional

from backend.config import (
    CLASS_DISTRIBUTION_FILE,
    CONFUSION_MATRIX_FILE,
    LABEL_MAP_FILE,
    MODEL_BACKUPS_DIR,
    MODEL_COMPARISON_FILE,
    MODEL_FILE,
    MODEL_VERSIONS_DIR,
    PER_CLASS_REPORT_FILE,
    SAVED_MODEL_DIR,
    TRAINING_CURVES_FILE,
    TRAINING_HISTORY_FILE,
    TRAINING_METRICS_FILE,
)

VERSION_ARTIFACTS = [
    MODEL_FILE.name,
    LABEL_MAP_FILE.name,
    TRAINING_METRICS_FILE.name,
    TRAINING_HISTORY_FILE.name,
    TRAINING_CURVES_FILE.name,
    CONFUSION_MATRIX_FILE.name,
    CLASS_DISTRIBUTION_FILE.name,
    PER_CLASS_REPORT_FILE.name,
    MODEL_COMPARISON_FILE.name,
    "training_config.json",
]


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ensure_active_model_registered(
    saved_model_dir: Path = SAVED_MODEL_DIR,
    versions_dir: Path = MODEL_VERSIONS_DIR,
) -> Optional[str]:
    """
    If an active trained model exists in model/saved_model/ without a corresponding
    entry in model/saved_model/versions/, register a clean backup snapshot without
    modifying or deleting the active model.
    """
    model_file = saved_model_dir / MODEL_FILE.name
    label_file = saved_model_dir / LABEL_MAP_FILE.name
    if not model_file.exists() or not label_file.exists():
        return None

    versions_dir.mkdir(parents=True, exist_ok=True)
    label_data = _read_json_safe(label_file)
    version_id = str(label_data.get("version_id") or "").strip()

    if not version_id:
        trained_at = str(label_data.get("trained_at") or datetime.now().isoformat(timespec="seconds"))
        clean_ts = trained_at.replace("-", "").replace(":", "").replace("T", "_")
        version_id = f"v_{clean_ts}"

    target_dir = versions_dir / version_id
    if not target_dir.exists():
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in VERSION_ARTIFACTS:
            src = saved_model_dir / name
            if src.exists():
                shutil.copy2(src, target_dir / name)
        # Ensure both snapshot and active label_map record the version_id
        for lmap_path in (target_dir / LABEL_MAP_FILE.name, label_file):
            if lmap_path.exists():
                payload = _read_json_safe(lmap_path)
                payload["version_id"] = version_id
                lmap_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    elif not label_data.get("version_id"):
        label_data["version_id"] = version_id
        label_file.write_text(json.dumps(label_data, indent=2), encoding="utf-8")

    return version_id


def save_version_snapshot(
    version_id: str,
    saved_model_dir: Path = SAVED_MODEL_DIR,
    versions_dir: Path = MODEL_VERSIONS_DIR,
    source_dir: Optional[Path] = None,
    status: str = "active",
) -> Path:
    """Copy artifacts from `source_dir` (default `saved_model_dir`) into a versioned snapshot directory."""
    src_root = source_dir or saved_model_dir
    versions_dir.mkdir(parents=True, exist_ok=True)
    ver_dir = versions_dir / version_id
    ver_dir.mkdir(parents=True, exist_ok=True)
    for name in VERSION_ARTIFACTS:
        src = src_root / name
        dst = ver_dir / name
        if src.exists() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    label_file = ver_dir / LABEL_MAP_FILE.name
    if label_file.exists():
        lmap = _read_json_safe(label_file)
        lmap["version_id"] = version_id
        lmap["status"] = status
        label_file.write_text(json.dumps(lmap, indent=2), encoding="utf-8")
    return ver_dir


def list_model_versions(
    saved_model_dir: Path = SAVED_MODEL_DIR,
    versions_dir: Path = MODEL_VERSIONS_DIR,
) -> List[Dict[str, Any]]:
    """List all saved model versions sorted newest first (active, candidate, or archived)."""
    ensure_active_model_registered(saved_model_dir=saved_model_dir, versions_dir=versions_dir)
    if not versions_dir.exists():
        return []

    active_label_data = _read_json_safe(saved_model_dir / LABEL_MAP_FILE.name)
    active_trained_at = active_label_data.get("trained_at")
    active_ver_id = active_label_data.get("version_id")

    versions: List[Dict[str, Any]] = []
    for ver_dir in sorted(versions_dir.iterdir(), reverse=True):
        if not ver_dir.is_dir():
            continue
        if not (ver_dir / MODEL_FILE.name).exists() or not (ver_dir / LABEL_MAP_FILE.name).exists():
            continue
        lmap = _read_json_safe(ver_dir / LABEL_MAP_FILE.name)
        metrics = _read_json_safe(ver_dir / TRAINING_METRICS_FILE.name)
        ver_id = ver_dir.name
        is_active = (
            (active_ver_id == ver_id)
            or (active_trained_at is not None and lmap.get("trained_at") == active_trained_at and active_ver_id is None)
        )
        raw_status = str(lmap.get("status") or ("active" if is_active else "archived")).strip().lower()
        status = "active" if is_active else ("candidate" if raw_status == "candidate" else "archived")
        versions.append(
            {
                "version_id": ver_id,
                "is_active": is_active,
                "status": status,
                "architecture": lmap.get("architecture", metrics.get("architecture", "gru")),
                "dataset_version_id": lmap.get("dataset_version_id", metrics.get("dataset_version_id", "—")),
                "trained_at": lmap.get("trained_at", "—"),
                "num_classes": len(lmap.get("class_names", [])),
                "class_names": lmap.get("class_names", []),
                "feature_mode": lmap.get(
                    "feature_mode",
                    "two_hands" if lmap.get("num_features") == 126 else "single_hand",
                ),
                "num_features": lmap.get("num_features", 63),
                "total_samples": metrics.get("total_samples", "—"),
                "test_accuracy": metrics.get("test_accuracy"),
                "macro_f1": metrics.get("macro_f1"),
                "val_accuracy_best": metrics.get("val_accuracy_best"),
                "inference_mean_ms": metrics.get("inference_mean_ms"),
                "path": str(ver_dir),
            }
        )
    return versions


def backup_active_model(
    saved_model_dir: Path = SAVED_MODEL_DIR,
    backups_dir: Path = MODEL_BACKUPS_DIR,
    tag: str = "auto",
) -> Optional[Path]:
    """Copy the current active production model files to an untouched timestamped backup."""
    model_file = saved_model_dir / MODEL_FILE.name
    if not model_file.exists():
        return None
    backups_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = backups_dir / f"{tag}_{ts}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in VERSION_ARTIFACTS:
        src = saved_model_dir / name
        if src.exists():
            shutil.copy2(src, dest / name)
    return dest


def approve_and_promote_version(
    version_id: str,
    saved_model_dir: Path = SAVED_MODEL_DIR,
    versions_dir: Path = MODEL_VERSIONS_DIR,
    backups_dir: Path = MODEL_BACKUPS_DIR,
) -> bool:
    """
    Safely back up the currently active production model, promote a candidate or
    archived model version to `model/saved_model/`, and stamp its promotion state.
    """
    ver_dir = versions_dir / version_id
    if not ver_dir.exists() or not (ver_dir / MODEL_FILE.name).exists():
        raise FileNotFoundError(f"Model version '{version_id}' not found.")

    ensure_active_model_registered(saved_model_dir=saved_model_dir, versions_dir=versions_dir)
    backup_active_model(saved_model_dir=saved_model_dir, backups_dir=backups_dir, tag="pre_promote")

    saved_model_dir.mkdir(parents=True, exist_ok=True)
    for name in VERSION_ARTIFACTS:
        src = ver_dir / name
        if src.exists():
            shutil.copy2(src, saved_model_dir / name)

    promoted_at = datetime.now().isoformat(timespec="seconds")
    for lmap_path in (saved_model_dir / LABEL_MAP_FILE.name, ver_dir / LABEL_MAP_FILE.name):
        if lmap_path.exists():
            lmap = _read_json_safe(lmap_path)
            lmap["version_id"] = version_id
            lmap["status"] = "active"
            lmap["promoted_at"] = promoted_at
            lmap_path.write_text(json.dumps(lmap, indent=2), encoding="utf-8")

    # Demote previous active flags on other versions to 'archived' cleanly
    for other_dir in versions_dir.iterdir():
        if not other_dir.is_dir() or other_dir.name == version_id:
            continue
        other_lmap_path = other_dir / LABEL_MAP_FILE.name
        if other_lmap_path.exists():
            other_lmap = _read_json_safe(other_lmap_path)
            if other_lmap.get("status") == "active":
                other_lmap["status"] = "archived"
                other_lmap_path.write_text(json.dumps(other_lmap, indent=2), encoding="utf-8")

    return True


def activate_model_version(
    version_id: str,
    saved_model_dir: Path = SAVED_MODEL_DIR,
    versions_dir: Path = MODEL_VERSIONS_DIR,
) -> bool:
    """Restore/promote a versioned model snapshot as the active production model."""
    return approve_and_promote_version(
        version_id=version_id,
        saved_model_dir=saved_model_dir,
        versions_dir=versions_dir,
        backups_dir=saved_model_dir / "backups",
    )
