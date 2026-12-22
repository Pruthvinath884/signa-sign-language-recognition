"""
Dataset integrity auditing, visual sample previewing, export/backup packaging,
version snapshots, and legal offline external video/image ingestion utilities.

CLI usage:
    python -m backend.dataset_tools audit
    python -m backend.dataset_tools backup
    python -m backend.dataset_tools import-videos --input-dir <PATH> --source INCLUDE-50
"""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import cv2
import numpy as np

from backend.collect_data import (
    create_session_id,
    list_gesture_samples,
    sanitize_label,
    save_gesture_sample,
)
from backend.config import (
    COLLECTED_DATA_DIR,
    COORDS_PER_LANDMARK,
    DATASET_BACKUPS_DIR,
    DATASET_SNAPSHOTS_DIR,
    NUM_FEATURES,
    NUM_HAND_LANDMARKS,
    SEQUENCE_LENGTH,
    TWO_HAND_FEATURES,
    get_catalog_entry,
)
from backend.hand_detection import HandDetector

_HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def audit_dataset_quality(
    collected_dir: Path = COLLECTED_DATA_DIR,
    recommended_samples_per_class: int = 15,
    recommended_sessions_per_class: int = 3,
) -> Dict[str, Any]:
    """
    Scan collected sequences and report integrity, session diversity, leakage risk,
    hand-mode compatibility, and per-class readiness warnings.
    """
    if not collected_dir.exists():
        return {
            "total_classes": 0,
            "total_samples": 0,
            "corrupted_files": [],
            "session_grouped_ready": False,
            "classes": [],
            "warnings": ["Collected dataset directory does not exist yet."],
        }

    corrupted_files: List[str] = []
    class_reports: List[Dict[str, Any]] = []
    warnings: List[str] = []
    total_samples = 0
    all_grouped_ready = True

    for label_dir in sorted(p for p in collected_dir.iterdir() if p.is_dir()):
        npy_files = sorted(label_dir.glob("*.npy"))
        if not npy_files:
            continue

        records = list_gesture_samples(label_dir.name, collected_dir=collected_dir)
        valid_count = 0
        one_hand_count = 0
        two_hand_count = 0
        signers = set()
        sessions = set()
        lightings = set()
        valid_frame_ratios: List[float] = []

        rec_by_name = {r["filename"]: r for r in records}
        for npy_file in npy_files:
            try:
                arr = np.load(npy_file).astype(np.float32)
            except Exception as exc:
                corrupted_files.append(f"{label_dir.name}/{npy_file.name} ({exc})")
                continue

            if arr.ndim not in (2, 3, 4) or arr.shape[0] < 1 or not np.all(np.isfinite(arr)):
                corrupted_files.append(f"{label_dir.name}/{npy_file.name} (invalid array)")
                continue

            flat = arr.reshape(arr.shape[0], -1)
            non_zero_frames = int(np.sum(np.abs(flat).sum(axis=1) > 1e-6))
            if non_zero_frames == 0:
                corrupted_files.append(f"{label_dir.name}/{npy_file.name} (all-zero landmarks)")
                continue

            valid_frame_ratios.append(non_zero_frames / max(1, arr.shape[0]))
            if (arr.ndim == 4 and arr.shape[1] == 2) or arr.shape[-1] == TWO_HAND_FEATURES:
                two_hand_count += 1
            else:
                one_hand_count += 1

            meta = rec_by_name.get(npy_file.name, {})
            signer = str(meta.get("signer") or "default").strip()
            sess = str(meta.get("session_id") or npy_file.stem.split("_seq_")[0]).strip()
            signers.add(signer)
            sessions.add(f"{signer}::{sess}")
            lightings.add(str(meta.get("lighting") or "normal"))
            valid_count += 1

        if valid_count == 0:
            continue

        total_samples += valid_count
        session_count = len(sessions)
        if session_count < recommended_sessions_per_class:
            all_grouped_ready = False
            warnings.append(
                f"{label_dir.name}: only {session_count} distinct session(s). Collect across "
                f">= {recommended_sessions_per_class} sessions/signers to prevent split leakage."
            )
        if valid_count < recommended_samples_per_class:
            warnings.append(
                f"{label_dir.name}: only {valid_count} samples (recommended >= {recommended_samples_per_class})."
            )

        catalog_meta = get_catalog_entry(label_dir.name)
        class_reports.append(
            {
                "label": label_dir.name,
                "category": catalog_meta.get("category", "Custom"),
                "sign_type": catalog_meta.get("sign_type", "dynamic"),
                "expected_hands": catalog_meta.get("hands", "1-Hand"),
                "samples": valid_count,
                "one_hand_samples": one_hand_count,
                "two_hand_samples": two_hand_count,
                "unique_signers": len(signers),
                "unique_sessions": session_count,
                "lighting_conditions": sorted(lightings),
                "avg_valid_frame_ratio": round(float(np.mean(valid_frame_ratios)), 3),
                "session_grouped_ready": session_count >= recommended_sessions_per_class,
            }
        )

    if len(class_reports) < 2:
        all_grouped_ready = False

    return {
        "audited_at": datetime.now().isoformat(timespec="seconds"),
        "total_classes": len(class_reports),
        "total_samples": total_samples,
        "corrupted_files": corrupted_files,
        "session_grouped_ready": all_grouped_ready,
        "classes": class_reports,
        "warnings": warnings,
    }


def create_dataset_snapshot(
    collected_dir: Path = COLLECTED_DATA_DIR,
    snapshots_dir: Path = DATASET_SNAPSHOTS_DIR,
    note: str = "",
) -> Dict[str, Any]:
    """Record an immutable SHA-256 dataset manifest snapshot under dataset/snapshots/."""
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now()
    snapshot_id = ts.strftime("ds_%Y%m%d_%H%M%S")

    hasher = hashlib.sha256()
    counts: Dict[str, int] = {}
    file_entries: List[str] = []

    if collected_dir.exists():
        for label_dir in sorted(p for p in collected_dir.iterdir() if p.is_dir()):
            npy_files = sorted(label_dir.glob("*.npy"))
            if not npy_files:
                continue
            counts[label_dir.name] = len(npy_files)
            for f in npy_files:
                rel = f"{label_dir.name}/{f.name}"
                file_entries.append(rel)
                hasher.update(rel.encode("utf-8"))
                hasher.update(f.read_bytes())

    audit = audit_dataset_quality(collected_dir=collected_dir)
    payload = {
        "dataset_version_id": snapshot_id,
        "created_at": ts.isoformat(timespec="seconds"),
        "note": note.strip(),
        "total_classes": len(counts),
        "total_samples": int(sum(counts.values())),
        "samples_per_class": counts,
        "content_sha256": hasher.hexdigest(),
        "session_grouped_ready": audit["session_grouped_ready"],
        "file_count": len(file_entries),
    }
    out_file = snapshots_dir / f"{snapshot_id}.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def export_dataset_backup(
    collected_dir: Path = COLLECTED_DATA_DIR,
    backups_dir: Path = DATASET_BACKUPS_DIR,
    output_zip_path: Optional[Path] = None,
) -> Path:
    """Export collected dataset sequences, metadata, and manifest into a clean ZIP archive."""
    backups_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = Path(output_zip_path) if output_zip_path else (backups_dir / f"signa_dataset_backup_{ts}.zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    snapshot = create_dataset_snapshot(
        collected_dir=collected_dir,
        snapshots_dir=DATASET_SNAPSHOTS_DIR,
        note=f"Backup exported to {zip_path.name}",
    )

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("dataset_manifest.json", json.dumps(snapshot, indent=2))
        if collected_dir.exists():
            for file_path in sorted(collected_dir.rglob("*")):
                if file_path.is_file() and file_path.suffix in (".npy", ".json", ".npz"):
                    zf.write(file_path, arcname=f"collected/{file_path.relative_to(collected_dir)}")

    return zip_path


def render_sample_filmstrip_rgb(
    sample_path: str | Path,
    panel_count: int = 4,
    panel_size: int = 175,
) -> np.ndarray:
    """
    Render a visual skeleton filmstrip of a saved .npy landmark sequence so admins
    can inspect keyframe hand shapes and motion before keeping or deleting a recording.
    """
    arr = np.load(sample_path).astype(np.float32)
    if arr.ndim == 2:
        if arr.shape[1] == TWO_HAND_FEATURES:
            arr = arr.reshape(arr.shape[0], 2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
        elif arr.shape[1] == NUM_FEATURES:
            arr = arr.reshape(arr.shape[0], 1, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
    elif arr.ndim == 3 and arr.shape[1:] == (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        arr = arr[:, np.newaxis, :, :]
    elif arr.ndim != 4 or arr.shape[2:] != (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        raise ValueError(f"Cannot render preview for shape {arr.shape}.")

    t_len = arr.shape[0]
    indices = np.linspace(0, max(0, t_len - 1), num=max(1, panel_count), dtype=int)
    panels: List[np.ndarray] = []

    for idx in indices:
        canvas = np.full((panel_size, panel_size, 3), 248, dtype=np.uint8)
        cv2.rectangle(canvas, (1, 1), (panel_size - 2, panel_size - 2), (220, 231, 239), 1)
        frame_hands = arr[idx]

        colors = [(2, 132, 199), (13, 148, 136)]
        for h_idx in range(frame_hands.shape[0]):
            pts = frame_hands[h_idx]
            if float(np.abs(pts).sum()) <= 1e-6:
                continue

            xs = pts[:, 0]
            ys = pts[:, 1]
            min_x, max_x = float(xs.min()), float(xs.max())
            min_y, max_y = float(ys.min()), float(ys.max())
            span = max(max_x - min_x, max_y - min_y, 1e-4)

            pad = 22.0
            usable = panel_size - 2 * pad
            cx = (min_x + max_x) * 0.5
            cy = (min_y + max_y) * 0.5

            px_pts: List[Tuple[int, int]] = []
            for p in pts:
                px = int(round(panel_size * 0.5 + ((float(p[0]) - cx) / span) * usable * 0.8))
                py = int(round(panel_size * 0.52 + ((float(p[1]) - cy) / span) * usable * 0.8))
                px_pts.append((int(np.clip(px, 6, panel_size - 6)), int(np.clip(py, 22, panel_size - 6))))

            color = colors[h_idx % len(colors)]
            for s, e in _HAND_CONNECTIONS:
                cv2.line(canvas, px_pts[s], px_pts[e], color, 2, cv2.LINE_AA)
            for j, pt in enumerate(px_pts):
                radius = 4 if j == 0 else 2
                cv2.circle(canvas, pt, radius, (15, 23, 42) if j == 0 else color, -1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"Frame {idx + 1}/{t_len}",
            (10, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (71, 85, 105),
            1,
            cv2.LINE_AA,
        )
        panels.append(canvas)

    strip_bgr = np.hstack(panels)
    return cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2RGB)


def import_video_file_to_sequence(
    video_path: Path,
    label: str,
    hands: int = 2,
    sequence_length: int = SEQUENCE_LENGTH,
    signer: str = "external_dataset",
    source: str = "licensed_video_import",
    session_id: Optional[str] = None,
    collected_dir: Path = COLLECTED_DATA_DIR,
    detector: Optional[HandDetector] = None,
) -> Optional[Path]:
    """
    Extract MediaPipe hand landmark sequences from a locally stored video clip
    (e.g., user-downloaded INCLUDE / INCLUDE-50 clip) and store under dataset/collected/.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    own_detector = detector is None
    if detector is None:
        detector = HandDetector(max_num_hands=2 if hands >= 2 else 1)

    frames_landmarks: List[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            det = detector.process_frame(bgr, draw=False)
            if det.hand_detected:
                if hands >= 2 and det.two_hand_landmarks is not None:
                    frames_landmarks.append(det.two_hand_landmarks.astype(np.float32))
                elif det.landmarks is not None:
                    frames_landmarks.append(det.landmarks.astype(np.float32))
    finally:
        cap.release()
        if own_detector:
            detector.close()

    if len(frames_landmarks) < 4:
        return None

    idx_arr = np.linspace(0, len(frames_landmarks) - 1, num=sequence_length)
    left_i = np.floor(idx_arr).astype(int)
    right_i = np.minimum(left_i + 1, len(frames_landmarks) - 1)
    alpha = (idx_arr - left_i).reshape((-1,) + (1,) * frames_landmarks[0].ndim).astype(np.float32)

    raw_stack = np.stack(frames_landmarks, axis=0)
    resampled = (1.0 - alpha) * raw_stack[left_i] + alpha * raw_stack[right_i]

    return save_gesture_sample(
        label=label,
        sequence=resampled.astype(np.float32),
        collected_dir=collected_dir,
        session_id=session_id or f"vid_{video_path.stem[:24]}",
        signer=signer,
        lighting="external",
        background="external",
        signing_speed="natural",
        handedness="both" if hands >= 2 else "right",
        sign_type="dynamic",
        source=source,
    )


def import_video_directory(
    input_dir: Path,
    hands: int = 2,
    max_per_class: Optional[int] = None,
    signer: str = "external_dataset",
    source: str = "INCLUDE_local",
    collected_dir: Path = COLLECTED_DATA_DIR,
) -> Dict[str, Any]:
    """
    Walk `<input_dir>/<CLASS_LABEL>/*.mp4` from a locally downloaded dataset (such as INCLUDE)
    and extract normalized MediaPipe sequences without touching raw video archives.
    """
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    detector = HandDetector(max_num_hands=2 if hands >= 2 else 1)
    imported_counts: Dict[str, int] = {}
    skipped_videos: List[str] = []

    try:
        for class_dir in sorted(p for p in input_dir.iterdir() if p.is_dir()):
            label = sanitize_label(class_dir.name)
            videos = [
                f for f in sorted(class_dir.rglob("*"))
                if f.is_file() and f.suffix.lower() in _VIDEO_EXTENSIONS
            ]
            if max_per_class is not None:
                videos = videos[:max_per_class]

            sess_id = f"{sanitize_label(source)}_{create_session_id()}"
            saved = 0
            for vid in videos:
                out = import_video_file_to_sequence(
                    video_path=vid,
                    label=label,
                    hands=hands,
                    signer=f"{signer}_{vid.stem[:12]}",
                    source=source,
                    session_id=sess_id,
                    collected_dir=collected_dir,
                    detector=detector,
                )
                if out is not None:
                    saved += 1
                else:
                    skipped_videos.append(str(vid))
            if saved > 0:
                imported_counts[label] = saved
    finally:
        detector.close()

    return {
        "imported_classes": len(imported_counts),
        "imported_sequences": int(sum(imported_counts.values())),
        "per_class": imported_counts,
        "skipped_videos": skipped_videos,
    }


def import_image_directory(
    input_dir: Path,
    hands: int = 2,
    max_per_class: Optional[int] = None,
    signer: str = "external_static",
    source: str = "Static_ISL_local",
    collected_dir: Path = COLLECTED_DATA_DIR,
) -> Dict[str, Any]:
    """
    Extract MediaPipe landmarks from locally stored static sign image folders
    `<input_dir>/<CLASS_LABEL>/*.jpg|*.png` and save short static-hold sequences.
    """
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    detector = HandDetector(max_num_hands=2 if hands >= 2 else 1)
    imported_counts: Dict[str, int] = {}
    skipped_images: List[str] = []

    try:
        for class_dir in sorted(p for p in input_dir.iterdir() if p.is_dir()):
            label = sanitize_label(class_dir.name)
            images = [
                f for f in sorted(class_dir.rglob("*"))
                if f.is_file() and f.suffix.lower() in _IMAGE_EXTENSIONS
            ]
            if max_per_class is not None:
                images = images[:max_per_class]

            sess_id = f"{sanitize_label(source)}_{create_session_id()}"
            saved = 0
            for img_path in images:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    skipped_images.append(str(img_path))
                    continue
                det = detector.process_frame(bgr, draw=False)
                if not det.hand_detected:
                    skipped_images.append(str(img_path))
                    continue
                frame_lm = (
                    det.two_hand_landmarks
                    if (hands >= 2 and det.two_hand_landmarks is not None)
                    else det.landmarks
                )
                if frame_lm is None:
                    skipped_images.append(str(img_path))
                    continue

                # Repeat static landmark geometry along temporal axis cleanly with sign_type='static'
                seq = np.repeat(frame_lm[np.newaxis, ...].astype(np.float32), SEQUENCE_LENGTH, axis=0)
                save_gesture_sample(
                    label=label,
                    sequence=seq,
                    collected_dir=collected_dir,
                    session_id=f"{sess_id}_{img_path.parent.name}",
                    signer=signer,
                    lighting="external",
                    background="external",
                    signing_speed="static",
                    handedness="both" if hands >= 2 else "right",
                    sign_type="static",
                    source=source,
                )
                saved += 1
            if saved > 0:
                imported_counts[label] = saved
    finally:
        detector.close()

    return {
        "imported_classes": len(imported_counts),
        "imported_sequences": int(sum(imported_counts.values())),
        "per_class": imported_counts,
        "skipped_images": skipped_images,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Signa ISL dataset audit, backup, and import CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("audit", help="Run dataset integrity and session-leakage audit.")
    sub.add_parser("backup", help="Export compressed ZIP backup of collected dataset.")
    sub.add_parser("snapshot", help="Record an immutable SHA-256 dataset snapshot.")

    vid_p = sub.add_parser("import-videos", help="Extract landmarks from local video folders.")
    vid_p.add_argument("--input-dir", type=Path, required=True)
    vid_p.add_argument("--hands", type=int, default=2, choices=[1, 2])
    vid_p.add_argument("--source", type=str, default="INCLUDE_local")
    vid_p.add_argument("--signer", type=str, default="external_dataset")
    vid_p.add_argument("--max-per-class", type=int, default=None)

    img_p = sub.add_parser("import-images", help="Extract landmarks from local static image folders.")
    img_p.add_argument("--input-dir", type=Path, required=True)
    img_p.add_argument("--hands", type=int, default=2, choices=[1, 2])
    img_p.add_argument("--source", type=str, default="Static_ISL_local")
    img_p.add_argument("--signer", type=str, default="external_static")
    img_p.add_argument("--max-per-class", type=int, default=None)

    args = parser.parse_args()
    if args.cmd == "audit":
        print(json.dumps(audit_dataset_quality(), indent=2))
    elif args.cmd == "backup":
        out = export_dataset_backup()
        print(f"Dataset backup saved to: {out}")
    elif args.cmd == "snapshot":
        snap = create_dataset_snapshot()
        print(json.dumps(snap, indent=2))
    elif args.cmd == "import-videos":
        res = import_video_directory(
            input_dir=args.input_dir,
            hands=args.hands,
            max_per_class=args.max_per_class,
            signer=args.signer,
            source=args.source,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "import-images":
        res = import_image_directory(
            input_dir=args.input_dir,
            hands=args.hands,
            max_per_class=args.max_per_class,
            signer=args.signer,
            source=args.source,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
