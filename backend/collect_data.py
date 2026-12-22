"""
Gesture dataset collection module and standalone CLI tool for Signa (ISL).

Captures 30-frame sequences of 21-point MediaPipe hand landmarks (1-hand or 2-hand)
from a live webcam, records session/signer/lighting/background metadata, supports
sample inspection and single-sample deletion, and stores samples under:
    dataset/collected/<GESTURE_LABEL>/sYYYYMMDD_HHMMSS_seq_0001.npy

CLI usage:
    python -m backend.collect_data
    python -m backend.collect_data --label NAMASTE --hands 2 --samples 20
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from backend.camera import WebcamManager
from backend.config import (
    COLLECTED_DATA_DIR,
    COORDS_PER_LANDMARK,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_GESTURES,
    NUM_FEATURES,
    NUM_HAND_LANDMARKS,
    PROCESSED_DATA_DIR,
    SEQUENCE_LENGTH,
    TWO_HAND_FEATURES,
)
from backend.hand_detection import HandDetector


def sanitize_label(label: str) -> str:
    """Sanitize a gesture label into a clean filesystem-safe directory name."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", label.strip())
    return cleaned.replace(" ", "_").upper() if cleaned.isascii() else cleaned


def ensure_dataset_dirs(
    collected_dir: Path = COLLECTED_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> None:
    """Create dataset collection and processed directories if they do not exist."""
    collected_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)


def get_available_gestures(collected_dir: Path = COLLECTED_DATA_DIR) -> List[str]:
    """
    Return the union of DEFAULT_GESTURES (starting with the 4 core signs) and any
    custom gesture directories found inside dataset/collected/.
    """
    ensure_dataset_dirs(collected_dir=collected_dir)
    gestures = list(DEFAULT_GESTURES)
    for item in sorted(collected_dir.iterdir()):
        if item.is_dir() and item.name not in gestures:
            gestures.append(item.name)
    return gestures


def create_session_id() -> str:
    """Generate a recording session identifier for session-aware dataset splitting."""
    return datetime.now().strftime("s%Y%m%d_%H%M%S")


def save_gesture_sample(
    label: str,
    sequence: np.ndarray,
    collected_dir: Path = COLLECTED_DATA_DIR,
    session_id: Optional[str] = None,
    signer: str = "default",
    lighting: str = "normal",
    background: str = "standard",
    signing_speed: str = "normal",
    camera_distance: str = "medium",
    handedness: str = "right",
    sign_type: str = "dynamic",
    source: str = "webcam",
    pose_sequence: Optional[np.ndarray] = None,
    face_sequence: Optional[np.ndarray] = None,
    unmirrored_anatomical: bool = True,
) -> Path:
    """
    Save a recorded (or imported) landmark sequence and variation metadata.

    Accepts variable sequence lengths T >= 1:
      - Single-hand raw landmarks: (T, 21, 3)
      - Two-hand raw landmarks:    (T, 2, 21, 3)
      - Legacy flattened:          (T, 63) or (T, 126)
    Optionally stores auxiliary pose/face sequences in a matching *_mm.npz sidecar.
    """
    if not label or not label.strip():
        raise ValueError("Gesture label must not be empty.")

    arr = np.asarray(sequence, dtype=np.float32)
    valid_1h = arr.ndim == 3 and arr.shape[0] >= 1 and arr.shape[1:] == (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
    valid_2h = arr.ndim == 4 and arr.shape[0] >= 1 and arr.shape[1:] == (2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
    valid_flat = arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] in (
        NUM_FEATURES,
        TWO_HAND_FEATURES,
    )
    if not (valid_1h or valid_2h or valid_flat):
        raise ValueError(
            f"Unsupported sample shape {arr.shape}. Expected (T, 21, 3), (T, 2, 21, 3), (T, 63), or (T, 126)."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Landmark sequence contains NaN or infinite values.")

    safe_label = sanitize_label(label)
    label_dir = collected_dir / safe_label
    label_dir.mkdir(parents=True, exist_ok=True)

    sess = session_id or create_session_id()
    existing_nums = []
    for f in label_dir.glob("*.npy"):
        match = re.search(r"_seq_(\d+)$", f.stem)
        if match:
            existing_nums.append(int(match.group(1)))
    next_idx = (max(existing_nums) + 1) if existing_nums else (len(list(label_dir.glob("*.npy"))) + 1)

    seq_path = label_dir / f"{sess}_seq_{next_idx:04d}.npy"
    np.save(seq_path, arr)

    has_mm = pose_sequence is not None or face_sequence is not None
    if has_mm:
        mm_path = seq_path.with_name(f"{seq_path.stem}_mm.npz")
        mm_payload = {}
        if pose_sequence is not None:
            mm_payload["pose"] = np.asarray(pose_sequence, dtype=np.float32)
        if face_sequence is not None:
            mm_payload["face"] = np.asarray(face_sequence, dtype=np.float32)
        np.savez_compressed(mm_path, **mm_payload)

    hand_mode = "2-Hand" if (valid_2h or arr.shape[-1] == TWO_HAND_FEATURES) else "1-Hand"
    meta_path = seq_path.with_suffix(".json")
    meta_payload = {
        "label": safe_label,
        "session_id": sess,
        "signer": (signer or "default").strip(),
        "lighting": (lighting or "normal").strip(),
        "background": (background or "standard").strip(),
        "signing_speed": (signing_speed or "normal").strip(),
        "camera_distance": (camera_distance or "medium").strip(),
        "handedness": (handedness or "right").strip(),
        "sign_type": (sign_type or "dynamic").strip(),
        "source": (source or "webcam").strip(),
        "unmirrored_anatomical": bool(unmirrored_anatomical),
        "has_multimodal_aux": has_mm,
        "hand_mode": hand_mode,
        "sequence_length": int(arr.shape[0]),
        "shape": list(arr.shape),
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return seq_path


def get_dataset_summary(collected_dir: Path = COLLECTED_DATA_DIR) -> Dict[str, int]:
    """Return mapping of {gesture_label: sample_count} for all collected gestures."""
    ensure_dataset_dirs(collected_dir=collected_dir)
    counts: Dict[str, int] = {}
    for item in sorted(collected_dir.iterdir()):
        if item.is_dir():
            samples = list(item.glob("*.npy"))
            if samples:
                counts[item.name] = len(samples)
    return counts


def list_gesture_samples(
    label: str,
    collected_dir: Path = COLLECTED_DATA_DIR,
) -> List[Dict[str, Any]]:
    """Return detailed metadata for every recorded sequence under `label`."""
    label_dir = collected_dir / sanitize_label(label)
    if not label_dir.exists():
        return []

    records: List[Dict[str, Any]] = []
    for npy_file in sorted(label_dir.glob("*.npy")):
        meta_file = npy_file.with_suffix(".json")
        meta: Dict[str, Any] = {}
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        records.append(
            {
                "filename": npy_file.name,
                "path": str(npy_file),
                "session_id": meta.get("session_id", npy_file.stem.split("_seq_")[0]),
                "hand_mode": meta.get("hand_mode", "1-Hand"),
                "sign_type": meta.get("sign_type", "dynamic"),
                "shape": str(tuple(meta["shape"])) if "shape" in meta else "—",
                "signer": meta.get("signer", "default"),
                "lighting": meta.get("lighting", "normal"),
                "background": meta.get("background", "standard"),
                "signing_speed": meta.get("signing_speed", "normal"),
                "camera_distance": meta.get("camera_distance", "medium"),
                "handedness": meta.get("handedness", "right"),
                "source": meta.get("source", "webcam"),
                "recorded_at": meta.get("recorded_at", "—"),
            }
        )
    return records


def delete_single_sample(sample_path: str | Path) -> bool:
    """Delete one individual recorded .npy sequence, sidecar .json metadata, and any *_mm.npz."""
    npy_path = Path(sample_path)
    deleted = False
    if npy_path.exists() and npy_path.is_file():
        npy_path.unlink()
        deleted = True
    json_path = npy_path.with_suffix(".json")
    if json_path.exists() and json_path.is_file():
        json_path.unlink()
    mm_path = npy_path.with_name(f"{npy_path.stem}_mm.npz")
    if mm_path.exists() and mm_path.is_file():
        mm_path.unlink()

    # Clean empty class directory
    parent = npy_path.parent
    if parent.exists() and parent.is_dir() and not any(parent.iterdir()):
        try:
            parent.rmdir()
        except OSError:
            pass
    return deleted


def delete_gesture_samples(label: str, collected_dir: Path = COLLECTED_DATA_DIR) -> int:
    """Delete all collected samples and metadata for a gesture label."""
    target_dir = collected_dir / sanitize_label(label)
    if not target_dir.exists():
        return 0
    npy_files = list(target_dir.glob("*.npy"))
    for f in list(target_dir.glob("*")):
        if f.is_file():
            f.unlink()
    try:
        target_dir.rmdir()
    except OSError:
        pass
    return len(npy_files)


def _prompt_gesture_label(collected_dir: Path) -> str:
    """Prompt the user in terminal to select or enter a gesture label."""
    gestures = get_available_gestures(collected_dir=collected_dir)
    print("\nAvailable ISL gesture vocabulary:")
    for idx, g in enumerate(gestures, start=1):
        print(f"  {idx:2d}. {g}")
    print("Type a number from the list OR enter a custom gesture label (e.g., NAMASTE):")

    choice = input("Gesture label: ").strip()
    if choice.isdigit():
        num = int(choice)
        if 1 <= num <= len(gestures):
            return gestures[num - 1]
    if not choice:
        raise ValueError("No gesture label entered.")
    return sanitize_label(choice)


def run_cli_collection(
    label: Optional[str] = None,
    num_samples: int = 15,
    hands: int = 1,
    sequence_length: int = SEQUENCE_LENGTH,
    camera_index: int = DEFAULT_CAMERA_INDEX,
    collected_dir: Path = COLLECTED_DATA_DIR,
    signer: str = "default",
    lighting: str = "normal",
    background: str = "standard",
    signing_speed: str = "normal",
    camera_distance: str = "medium",
    handedness: str = "right",
    sign_type: str = "dynamic",
) -> int:
    """
    Interactive OpenCV + MediaPipe window for collecting 1-hand or 2-hand gesture sequences.

    Controls inside the webcam window:
      - Press SPACE to start/pause recording
      - Press Q or ESC to stop safely
    """
    ensure_dataset_dirs(collected_dir=collected_dir)
    target_label = sanitize_label(label) if label else _prompt_gesture_label(collected_dir)
    session_id = create_session_id()
    max_hands = 2 if int(hands) >= 2 else 1

    cam = WebcamManager(camera_index=camera_index)
    ok, msg = cam.open(camera_index)
    if not ok:
        print(f"[ERROR] {msg}")
        return 0

    detector = HandDetector(max_num_hands=max_hands)
    if detector.init_error:
        print(f"[ERROR] {detector.init_error}")
        cam.release()
        return 0

    print(
        f"\n[Signa Collector] Label: '{target_label}' | Mode: {max_hands}-Hand | "
        f"Session: {session_id}"
    )
    print(f"Samples to record: {num_samples} | Frames per sample: {sequence_length}")
    print("  - Press SPACE in the preview window to begin recording.")
    print("  - Press Q or ESC at any time to stop safely.\n")

    saved_count = 0
    recording_active = False
    recorded_frames: List[np.ndarray] = []
    window_name = "Signa - ISL Dataset Collector (SPACE: Record | Q: Quit)"

    try:
        while saved_count < num_samples:
            ok_frame, bgr_frame, err = cam.read_frame(mirror=False)
            if not ok_frame or bgr_frame is None:
                print(f"[WARNING] {err}")
                break

            det = detector.process_frame(bgr_frame, draw=False)
            annotated_rgb = HandDetector.render_annotated_rgb(
                bgr_frame, det, mirror_display=True, public_overlay=False
            )
            display_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)

            cv2.rectangle(display_bgr, (10, 54), (630, 128), (255, 255, 255), -1)
            cv2.rectangle(display_bgr, (10, 54), (630, 128), (2, 132, 199), 2)
            status_line = (
                f"Label: {target_label} ({max_hands}-Hand) | "
                f"Sample: {saved_count + 1}/{num_samples} | Frames: {len(recorded_frames)}/{sequence_length}"
            )
            cv2.putText(
                display_bgr,
                status_line,
                (20, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )

            hint_line = (
                "RECORDING... keep hand(s) clearly visible"
                if recording_active
                else "Press SPACE to record | Q/ESC to quit"
            )
            hint_color = (13, 148, 136) if recording_active else (71, 85, 105)
            cv2.putText(
                display_bgr,
                hint_line,
                (20, 112),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                hint_color,
                1,
                cv2.LINE_AA,
            )

            if recording_active and det.hand_detected:
                if max_hands == 2 and det.two_hand_landmarks is not None:
                    recorded_frames.append(det.two_hand_landmarks.astype(np.float32))
                elif det.landmarks is not None:
                    recorded_frames.append(det.landmarks.astype(np.float32))

                if len(recorded_frames) >= sequence_length:
                    seq_arr = np.stack(recorded_frames[:sequence_length], axis=0)
                    out_file = save_gesture_sample(
                        label=target_label,
                        sequence=seq_arr,
                        collected_dir=collected_dir,
                        session_id=session_id,
                        signer=signer,
                        lighting=lighting,
                        background=background,
                        signing_speed=signing_speed,
                        camera_distance=camera_distance,
                        handedness=handedness,
                        sign_type=sign_type,
                        source="webcam_cli",
                        unmirrored_anatomical=True,
                    )
                    saved_count += 1
                    recorded_frames.clear()
                    print(f"  Saved sample {saved_count}/{num_samples} -> {out_file.name}")
                    if saved_count < num_samples:
                        time.sleep(0.55)

            cv2.imshow(window_name, display_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("Collection stopped safely by user.")
                break
            if key == 32:
                recording_active = not recording_active
                if not recording_active:
                    recorded_frames.clear()
    finally:
        cam.release()
        detector.close()
        cv2.destroyAllWindows()

    print(f"\nFinished: saved {saved_count} sequence(s) for '{target_label}'.")
    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect 21-landmark ISL gesture sequences via webcam for Signa."
    )
    parser.add_argument("--label", type=str, default=None, help="Target gesture label.")
    parser.add_argument("--samples", type=int, default=15, help="Number of sequences to collect.")
    parser.add_argument("--hands", type=int, default=1, choices=[1, 2], help="1-Hand or 2-Hand mode.")
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX, help="Webcam index.")
    parser.add_argument("--signer", type=str, default="default", help="Signer identifier tag.")
    parser.add_argument("--lighting", type=str, default="normal", help="Lighting condition tag.")
    parser.add_argument("--background", type=str, default="standard", help="Background tag.")
    parser.add_argument("--speed", type=str, default="normal", help="Signing speed (slow/normal/fast).")
    parser.add_argument("--distance", type=str, default="medium", help="Camera distance (close/medium/far).")
    parser.add_argument("--handedness", type=str, default="right", help="Signing hand (right/left/both).")
    parser.add_argument("--sign-type", type=str, default="dynamic", choices=["static", "dynamic"], help="Static or dynamic gesture.")
    parser.add_argument("--frames", type=int, default=SEQUENCE_LENGTH, help="Frames to capture per sequence.")
    args = parser.parse_args()

    run_cli_collection(
        label=args.label,
        num_samples=args.samples,
        hands=args.hands,
        sequence_length=args.frames,
        camera_index=args.camera,
        signer=args.signer,
        lighting=args.lighting,
        background=args.background,
        signing_speed=args.speed,
        camera_distance=args.distance,
        handedness=args.handedness,
        sign_type=args.sign_type,
    )


if __name__ == "__main__":
    main()
