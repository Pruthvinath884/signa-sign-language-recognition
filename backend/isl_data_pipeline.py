"""
Phase 3 & 4 Unified ISL Data Preparation Pipeline (Dynamic Sequences + Static Frame Branch).

Strictly enforces:
  1. Static images NEVER fabricated into fake 30-frame movement sequences.
  2. Official train/val/test split boundaries preserved (`INCLUDE-50`, `RealSign62`) with
     deduplication by SHA-256 content digest.
  3. Canonical feature extraction & normalization (`two_hands_rel` 136-D & `hands_pose` 160-D)
     mathematically identical between offline datasets and live Signa webcam inference.
"""

from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import pandas as pd

from backend.collect_data import get_dataset_summary
from backend.config import (
    COLLECTED_DATA_DIR,
    COORDS_PER_LANDMARK,
    HAND_LANDMARKER_TASK_FILE,
    NUM_FEATURES,
    NUM_HAND_LANDMARKS,
    POSE_FEATURES,
    SEQUENCE_LENGTH,
    TWO_HAND_REL_FEATURES,
)
from backend.dataset_downloader import DATA_METADATA_DIR, DATA_PROCESSED_DIR, DATA_RAW_DIR
from backend.hand_detection import HandDetector
from backend.multimodal_features import normalize_pose_landmarks
from backend.prepare_dataset import _split_dataset_indices
from backend.preprocessing import (
    normalize_landmarks,
    normalize_two_hand_rel_landmarks,
    resample_sequence_length,
)
from backend.vocabulary_inventory import _normalize_include_label

HANDS_POSE_FEATURES = TWO_HAND_REL_FEATURES + POSE_FEATURES  # 136 + 24 = 160

STAGE3_COMMON_VOCAB = {
    "HELLO",
    "YES",
    "NO",
    "THANK_YOU",
    "OKAY",
    "GOOD_MORNING",
    "HAPPY",
    "GOOD",
    "I",
    "IT",
    "YOU_PLURAL",
    "FATHER",
    "BROTHER",
    "FRIEND",
    "BOY",
    "GIRL",
    "HOUSE",
    "SCHOOL",
    "HOSPITAL",
    "MARKET",
    "COURT",
    "BANK",
    "TIME",
    "MONDAY",
    "YEAR",
    "CAR",
    "CELL_PHONE",
    "PEN",
}


def _rtislt_frame_to_136_and_pose(frame_225: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a single 225-D frame from `INCLUDE-50` Holistic landmarks
    ([Left 63, Right 63, Pose 99]) into Signa canonical vectors:
      - 136-D `two_hands_rel` (scale/translation invariant, matching live webcam HandDetector)
      - 24-D upper-body `pose` (mid-shoulder normalized joints [0,7,11,12,13,14,15,16])
    """
    lh = frame_225[0:63].reshape(NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
    rh = frame_225[63:126].reshape(NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
    two_hand = np.stack([lh, rh], axis=0).astype(np.float32)
    vec_136 = normalize_two_hand_rel_landmarks(two_hand)

    pose_33 = frame_225[126:225].reshape(33, 3).astype(np.float32)
    vec_pose24 = normalize_pose_landmarks(pose_33)
    return vec_136, vec_pose24


def _load_rtislt_include50_sequences(
    sequence_length: int = SEQUENCE_LENGTH,
    include_pose: bool = False,
) -> List[Dict[str, Any]]:
    """Load and canonically normalize all 958 INCLUDE-50 Holistic sequences preserving splits."""
    root = DATA_RAW_DIR / "include50_rtislt" / "extracted" / "RTISLT-main"
    manifest_path = root / "data" / "include" / "metadata" / "include50_manifest.csv"
    lm_root = root / "data" / "landmarks" / "include50"
    if not manifest_path.exists() or not lm_root.exists():
        return []

    df = pd.read_csv(manifest_path)
    records: List[Dict[str, Any]] = []
    seen_hashes = set()

    for _, row in df.iterrows():
        split = str(row["split"]).strip().lower()
        cat = str(row["parent_label"]).strip()
        raw_lbl = str(row["label"]).strip()
        video_rel = str(row["video_path"]).strip()
        video_stem = Path(video_rel).stem

        # Match `Cat_CleanLabel_VideoStem.npy` naming inside train/val/test
        npy_candidates = list((lm_root / split).glob(f"*_{video_stem}.npy"))
        if not npy_candidates:
            continue
        npy_path = npy_candidates[0]
        try:
            raw_arr = np.load(npy_path).astype(np.float32)
        except Exception:
            continue
        if raw_arr.ndim != 2 or raw_arr.shape[1] != 225 or len(raw_arr) < 4 or not np.all(np.isfinite(raw_arr)):
            continue

        # Ensure enough hand activity (not corrupted empty tracking)
        hand_energy = np.abs(raw_arr[:, 0:126]).sum(axis=1)
        if float(np.mean(hand_energy > 1e-6)) < 0.20:
            continue

        res_raw = resample_sequence_length(raw_arr, sequence_length)
        frames_136 = []
        frames_pose = []
        for fr in res_raw:
            v136, vp24 = _rtislt_frame_to_136_and_pose(fr)
            if include_pose:
                frames_pose.append(np.concatenate([v136, vp24], axis=0))
            else:
                frames_136.append(v136)

        seq_arr = np.stack(frames_pose if include_pose else frames_136, axis=0).astype(np.float32)
        digest = hashlib.sha256(seq_arr.tobytes()).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)

        norm_lbl = _normalize_include_label(raw_lbl)
        records.append(
            {
                "label": norm_lbl,
                "original_label": raw_lbl,
                "category": cat,
                "split": split if split in ("train", "val", "test") else "train",
                "source": "include50_rtislt",
                "signer": f"include_{video_stem}",
                "sequence": seq_arr,
                "has_pose": include_pose,
            }
        )
    return records


def _unflip_legacy_mirrored_sample(arr: np.ndarray) -> np.ndarray:
    """
    Convert legacy Signa webcam `.npy` sequences recorded under `mirror=True`
    to canonical unmirrored anatomical coordinates (`x -> 1.0 - x`, and L/R swap for 2-hand)
    so Signa Core 4 matches INCLUDE-50 / RealSign62 seamlessly without mutating disk files.
    """
    out = np.asarray(arr, dtype=np.float32).copy()
    if out.ndim == 3:
        active = np.max(np.abs(out), axis=(1, 2)) > 1e-7
        out[active, :, 0] = 1.0 - out[active, :, 0]
    elif out.ndim == 4:
        active = np.max(np.abs(out), axis=(2, 3)) > 1e-7
        out[active, :, 0] = 1.0 - out[active, :, 0]
        out = out[:, [1, 0], :, :]
    return out


def _load_signa_native_sequences(
    sequence_length: int = SEQUENCE_LENGTH,
    include_pose: bool = False,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """
    Load Signa's native webcam collected sequences (`HELLO`, `YES`, `NO`, `THANK_YOU`)
    into the exact canonical 136-D (or zero-pose-padded 160-D) space with split assignments.
    """
    counts = get_dataset_summary(COLLECTED_DATA_DIR)
    if not counts:
        return []

    raw_items: List[Dict[str, Any]] = []
    seen_hashes = set()
    for label_dir in sorted(p for p in COLLECTED_DATA_DIR.iterdir() if p.is_dir()):
        for f in sorted(label_dir.glob("*.npy")):
            try:
                arr = np.load(f).astype(np.float32)
            except Exception:
                continue
            if arr.ndim not in (3, 4) or not np.all(np.isfinite(arr)):
                continue

            meta_file = f.with_suffix(".json")
            meta = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    pass
            if not bool(meta.get("unmirrored_anatomical", False)):
                arr = _unflip_legacy_mirrored_sample(arr)

            res = resample_sequence_length(arr, sequence_length)
            vecs = []
            for frame in res:
                v136 = normalize_two_hand_rel_landmarks(frame)
                if include_pose:
                    vecs.append(np.concatenate([v136, np.zeros((POSE_FEATURES,), dtype=np.float32)], axis=0))
                else:
                    vecs.append(v136)
            seq_arr = np.stack(vecs, axis=0).astype(np.float32)
            digest = hashlib.sha256(seq_arr.tobytes()).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            sess = str(meta.get("session_id") or f.stem.split("_seq_")[0])
            signer = str(meta.get("signer") or "signa_native")
            raw_items.append(
                {
                    "label": label_dir.name,
                    "original_label": label_dir.name,
                    "category": "Core & Local Collected",
                    "group": f"{label_dir.name}::{signer}::{sess}",
                    "source": "signa_native_webcam",
                    "signer": signer,
                    "sequence": seq_arr,
                    "has_pose": False,
                }
            )

    if not raw_items:
        return []

    class_names = sorted({it["label"] for it in raw_items})
    lbl_to_idx = {c: i for i, c in enumerate(class_names)}
    y_arr = np.array([lbl_to_idx[it["label"]] for it in raw_items], dtype=np.int64)
    g_arr = np.array([it["group"] for it in raw_items], dtype=object)

    tr_idx, va_idx, te_idx, _ = _split_dataset_indices(
        y_arr, g_arr, class_names, test_size=0.2, val_size=0.15, random_state=random_state
    )
    split_map = {}
    for i in tr_idx:
        split_map[int(i)] = "train"
    for i in va_idx:
        split_map[int(i)] = "val"
    for i in te_idx:
        split_map[int(i)] = "test"

    out: List[Dict[str, Any]] = []
    for idx, it in enumerate(raw_items):
        out.append(
            {
                "label": it["label"],
                "original_label": it["original_label"],
                "category": it["category"],
                "split": split_map.get(idx, "train"),
                "source": it["source"],
                "signer": it["signer"],
                "sequence": it["sequence"],
                "has_pose": it["has_pose"],
            }
        )
    return out


def _load_include_hf_ccby_sequences(
    sequence_length: int = SEQUENCE_LENGTH,
    include_pose: bool = False,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """
    Extract & cache unmirrored 2-hand 21-point landmarks from verified CC-BY-4.0
    `INCLUDE` MP4 clips (`FRIEND`, `HOSPITAL`, `MARKET`, `OKAY`, `SCHOOL`) into
    canonical 136-D (or zero-pose-padded 160-D) space with signer-grouped splits.
    """
    raw_dir = DATA_RAW_DIR / "include_hf_ccby"
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        return []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest:
        return []

    cache_dir = DATA_PROCESSED_DIR / "include_hf_ccby_landmarks"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not HAND_LANDMARKER_TASK_FILE.exists():
        _tmp = HandDetector(max_num_hands=2)
        _tmp.close()

    landmarker = None
    try:
        items_meta: List[Dict[str, Any]] = []
        seen_hashes = set()

        for row in manifest:
            word = str(row["word"]).strip().upper()
            vpath = raw_dir / row["local_path"]
            if not vpath.exists():
                continue
            npz_cache = cache_dir / word / f"{vpath.stem}.npz"
            npz_cache.parent.mkdir(parents=True, exist_ok=True)

            if npz_cache.exists():
                with np.load(npz_cache) as d:
                    seq_136 = d["seq_136"].astype(np.float32)
            else:
                if landmarker is None:
                    opts = mp_vision.HandLandmarkerOptions(
                        base_options=mp_tasks.BaseOptions(model_asset_path=str(HAND_LANDMARKER_TASK_FILE)),
                        running_mode=mp_vision.RunningMode.IMAGE,
                        num_hands=2,
                        min_hand_detection_confidence=0.45,
                    )
                    landmarker = mp_vision.HandLandmarker.create_from_options(opts)

                cap = cv2.VideoCapture(str(vpath))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                raw_frames: List[np.ndarray] = []
                if total_frames > 0:
                    indices = np.linspace(0, max(0, total_frames - 1), min(40, total_frames), dtype=int)
                    want = set(indices.tolist())
                    fidx = 0
                    while True:
                        ok, bgr = cap.read()
                        if not ok or bgr is None:
                            break
                        if fidx in want:
                            raw_frames.append(bgr)
                        fidx += 1
                else:
                    while len(raw_frames) < 40:
                        ok, bgr = cap.read()
                        if not ok or bgr is None:
                            break
                        raw_frames.append(bgr)
                cap.release()
                if len(raw_frames) < 6:
                    continue

                extracted_2h: List[np.ndarray] = []
                valid_count = 0
                for bgr in raw_frames:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                    res = landmarker.detect(mp_img)
                    two_h = np.zeros((2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK), dtype=np.float32)
                    if res.hand_landmarks:
                        valid_count += 1
                        for h_idx, hand_lms in enumerate(res.hand_landmarks[:2]):
                            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
                            side = "right"
                            if res.handedness and h_idx < len(res.handedness) and res.handedness[h_idx]:
                                side = str(res.handedness[h_idx][0].category_name).lower()
                            slot = 0 if "left" in side else 1
                            if float(np.max(np.abs(two_h[slot]))) > 1e-7:
                                slot = 1 - slot
                            two_h[slot] = coords
                    extracted_2h.append(two_h)

                if valid_count / max(1, len(extracted_2h)) < 0.25:
                    continue
                res_seq = resample_sequence_length(np.stack(extracted_2h, axis=0), sequence_length)
                seq_136 = np.stack([normalize_two_hand_rel_landmarks(fr) for fr in res_seq], axis=0).astype(np.float32)
                np.savez_compressed(npz_cache, seq_136=seq_136)

            if seq_136.shape != (sequence_length, TWO_HAND_REL_FEATURES):
                continue
            digest = hashlib.sha256(seq_136.tobytes()).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            seq_out = (
                np.concatenate([seq_136, np.zeros((sequence_length, POSE_FEATURES), dtype=np.float32)], axis=1)
                if include_pose
                else seq_136
            )
            signer_raw = str(row.get("signer") or vpath.stem)
            items_meta.append(
                {
                    "label": word,
                    "original_label": word,
                    "category": "Daily Living & Places",
                    "group": f"{word}::{signer_raw}",
                    "source": "include_hf_ccby",
                    "signer": signer_raw,
                    "sequence": seq_out.astype(np.float32),
                    "has_pose": False,
                }
            )
    finally:
        if landmarker is not None:
            landmarker.close()

    if not items_meta:
        return []

    class_names = sorted({it["label"] for it in items_meta})
    lbl_map = {c: i for i, c in enumerate(class_names)}
    y_arr = np.array([lbl_map[it["label"]] for it in items_meta], dtype=np.int64)
    g_arr = np.array([it["group"] for it in items_meta], dtype=object)
    tr_i, va_i, te_i, _ = _split_dataset_indices(y_arr, g_arr, class_names, test_size=0.2, val_size=0.15, random_state=random_state)
    sp_map = {int(i): "train" for i in tr_i}
    for i in va_i:
        sp_map[int(i)] = "val"
    for i in te_i:
        sp_map[int(i)] = "test"

    out: List[Dict[str, Any]] = []
    for idx, it in enumerate(items_meta):
        out.append(
            {
                "label": it["label"],
                "original_label": it["original_label"],
                "category": it["category"],
                "split": sp_map.get(idx, "train"),
                "source": it["source"],
                "signer": it["signer"],
                "sequence": it["sequence"],
                "has_pose": it["has_pose"],
            }
        )
    return out


def prepare_dynamic_isl_dataset(
    stage: str = "stage4_full52",
    include_pose: bool = False,
    sequence_length: int = SEQUENCE_LENGTH,
    out_subdir: str = "sequences",
) -> Dict[str, Any]:
    """
    Build clean train/val/test tensors for Stages 1/3/4 Dynamic GRU training without
    data leakage across INCLUDE splits and with exact live-inference feature parity.
    """
    out_dir = DATA_PROCESSED_DIR / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    DATA_METADATA_DIR.mkdir(parents=True, exist_ok=True)

    native_recs = _load_signa_native_sequences(sequence_length=sequence_length, include_pose=include_pose)
    inc_recs = _load_rtislt_include50_sequences(sequence_length=sequence_length, include_pose=include_pose)
    inc_extra_recs = _load_include_hf_ccby_sequences(sequence_length=sequence_length, include_pose=include_pose)

    if stage == "stage1_core4":
        combined = native_recs
    elif stage == "stage3_common":
        combined = [r for r in (native_recs + inc_recs + inc_extra_recs) if r["label"] in STAGE3_COMMON_VOCAB]
    else:  # stage4_full52 (all verified dynamic classes including INCLUDE extras)
        combined = native_recs + inc_recs + inc_extra_recs

    if not combined:
        raise RuntimeError(f"No dynamic sequences available for stage '{stage}'.")

    class_names = sorted({r["label"] for r in combined})
    lbl_to_idx = {c: i for i, c in enumerate(class_names)}

    splits: Dict[str, Tuple[List[np.ndarray], List[int], List[Dict[str, str]]]] = {
        "train": ([], [], []),
        "val": ([], [], []),
        "test": ([], [], []),
    }
    per_class_counts: Dict[str, Dict[str, int]] = {
        c: {"train": 0, "val": 0, "test": 0, "total": 0} for c in class_names
    }
    source_counts: Dict[str, int] = {}

    for rec in combined:
        sp = rec["split"]
        cls_name = rec["label"]
        splits[sp][0].append(rec["sequence"])
        splits[sp][1].append(lbl_to_idx[cls_name])
        splits[sp][2].append(
            {"label": cls_name, "source": rec["source"], "category": rec["category"], "signer": rec["signer"]}
        )
        per_class_counts[cls_name][sp] += 1
        per_class_counts[cls_name]["total"] += 1
        source_counts[rec["source"]] = source_counts.get(rec["source"], 0) + 1

    saved_shapes = {}
    for sp, (xs, ys, metas) in splits.items():
        X_arr = np.stack(xs, axis=0).astype(np.float32) if xs else np.empty((0, sequence_length, TWO_HAND_REL_FEATURES), dtype=np.float32)
        y_arr = np.asarray(ys, dtype=np.int64)
        np.save(out_dir / f"X_{sp}.npy", X_arr)
        np.save(out_dir / f"y_{sp}.npy", y_arr)
        (out_dir / f"{sp}_metadata.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")
        saved_shapes[sp] = list(X_arr.shape)

    n_features = HANDS_POSE_FEATURES if include_pose else TWO_HAND_REL_FEATURES
    feature_mode = "multimodal_pose" if include_pose else "two_hands_rel"
    summary = {
        "prepared_at": datetime.now().isoformat(timespec="seconds"),
        "stage": stage,
        "feature_mode": feature_mode,
        "sequence_length": int(sequence_length),
        "num_features": int(n_features),
        "num_classes": len(class_names),
        "class_names": class_names,
        "label_to_index": lbl_to_idx,
        "source_sample_counts": source_counts,
        "split_shapes": saved_shapes,
        "per_class_counts": per_class_counts,
    }
    (out_dir / "dynamic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (DATA_METADATA_DIR / "label_mapping.json").write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "dynamic_stage": stage,
                "dynamic_feature_mode": feature_mode,
                "dynamic_num_features": n_features,
                "dynamic_class_names": class_names,
                "dynamic_label_to_index": lbl_to_idx,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def extract_realsign62_static_landmarks(
    max_train_per_class: Optional[int] = None,
    max_test_per_class: Optional[int] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Extract canonical static 136-D MediaPipe hand landmarks from verified CC0-1.0
    `RealSign62` ISL fingerspelling images (`Training/` & `Testing/` splits kept strictly separate)
    using `RunningMode.IMAGE` (independent per-photo detection, zero cross-frame tracking bleed).
    Never synthesizes fake video frames!
    """
    out_dir = DATA_PROCESSED_DIR / "landmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_root = None
    for cand in (DATA_RAW_DIR / "realsign62" / "extracted").glob("**/Training"):
        train_root = cand
        break
    if train_root is None or not train_root.exists():
        raise FileNotFoundError("RealSign62 extracted Training/ directory not found yet.")
    test_root = train_root.parent / "Testing"

    class_dirs = sorted(p for p in train_root.iterdir() if p.is_dir())
    class_names = [p.name.strip().upper() for p in class_dirs]
    lbl_to_idx = {c: i for i, c in enumerate(class_names)}

    if not HAND_LANDMARKER_TASK_FILE.exists():
        # Ensure hand_landmarker.task is initialized cleanly if missing
        _tmp = HandDetector(max_num_hands=2)
        _tmp.close()

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(HAND_LANDMARKER_TASK_FILE)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.45,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)
    rng = np.random.RandomState(random_state)
    seen_img_hashes = set()

    X_tr, y_tr, X_val, y_val, X_te, y_te = [], [], [], [], [], []
    stats_per_class: Dict[str, Dict[str, int]] = {}
    corrupted_count = 0
    no_hand_count = 0
    two_hand_hits = 0
    one_hand_hits = 0

    def _extract_img_list(paths: List[Path]) -> List[np.ndarray]:
        nonlocal corrupted_count, no_hand_count, two_hand_hits, one_hand_hits
        vecs: List[np.ndarray] = []
        for p in paths:
            try:
                raw_b = p.read_bytes()
            except Exception:
                corrupted_count += 1
                continue
            digest = hashlib.sha256(raw_b).hexdigest()
            if digest in seen_img_hashes:
                continue
            seen_img_hashes.add(digest)
            arr = np.frombuffer(raw_b, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                corrupted_count += 1
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = landmarker.detect(mp_img)
            n_hands = len(res.hand_landmarks)
            if n_hands == 0:
                no_hand_count += 1
                continue

            two_hand = np.zeros((2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK), dtype=np.float32)
            for idx_h, hand_lms in enumerate(res.hand_landmarks[:2]):
                coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
                side = "right"
                if res.handedness and idx_h < len(res.handedness) and res.handedness[idx_h]:
                    side = str(res.handedness[idx_h][0].category_name).lower()
                slot = 0 if "left" in side else 1
                if float(np.max(np.abs(two_hand[slot]))) > 1e-7:
                    slot = 1 - slot
                two_hand[slot] = coords

            if n_hands >= 2:
                two_hand_hits += 1
            else:
                one_hand_hits += 1
            vecs.append(normalize_two_hand_rel_landmarks(two_hand))
        return vecs

    try:
        for cls_dir in class_dirs:
            cls_name = cls_dir.name.strip().upper()
            cidx = lbl_to_idx[cls_name]
            tr_files = sorted(f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png"))
            rng.shuffle(tr_files)
            if max_train_per_class is not None:
                tr_files = tr_files[:max_train_per_class]

            tr_vecs = _extract_img_list(tr_files)
            n_val = max(1, int(round(len(tr_vecs) * 0.15))) if len(tr_vecs) >= 6 else 0
            for v in tr_vecs[n_val:]:
                X_tr.append(v)
                y_tr.append(cidx)
            for v in tr_vecs[:n_val]:
                X_val.append(v)
                y_val.append(cidx)

            te_vecs: List[np.ndarray] = []
            cls_test_dir = test_root / cls_dir.name
            if cls_test_dir.exists():
                te_files = sorted(f for f in cls_test_dir.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png"))
                rng.shuffle(te_files)
                if max_test_per_class is not None:
                    te_files = te_files[:max_test_per_class]
                te_vecs = _extract_img_list(te_files)
                for v in te_vecs:
                    X_te.append(v)
                    y_te.append(cidx)

            stats_per_class[cls_name] = {
                "train": max(0, len(tr_vecs) - n_val),
                "val": n_val,
                "test": len(te_vecs),
            }
    finally:
        landmarker.close()

    X_train_a = np.stack(X_tr, axis=0).astype(np.float32) if X_tr else np.empty((0, TWO_HAND_REL_FEATURES), dtype=np.float32)
    X_val_a = np.stack(X_val, axis=0).astype(np.float32) if X_val else np.empty((0, TWO_HAND_REL_FEATURES), dtype=np.float32)
    X_test_a = np.stack(X_te, axis=0).astype(np.float32) if X_te else np.empty((0, TWO_HAND_REL_FEATURES), dtype=np.float32)

    np.save(out_dir / "X_train_static.npy", X_train_a)
    np.save(out_dir / "y_train_static.npy", np.asarray(y_tr, dtype=np.int64))
    np.save(out_dir / "X_val_static.npy", X_val_a)
    np.save(out_dir / "y_val_static.npy", np.asarray(y_val, dtype=np.int64))
    np.save(out_dir / "X_test_static.npy", X_test_a)
    np.save(out_dir / "y_test_static.npy", np.asarray(y_te, dtype=np.int64))

    summary = {
        "prepared_at": datetime.now().isoformat(timespec="seconds"),
        "source": "RealSign62 (CC0-1.0)",
        "feature_mode": "static_two_hands_rel",
        "num_features": int(TWO_HAND_REL_FEATURES),
        "num_classes": len(class_names),
        "class_names": class_names,
        "train_samples": int(len(X_train_a)),
        "val_samples": int(len(X_val_a)),
        "test_samples": int(len(X_test_a)),
        "two_hand_detections": two_hand_hits,
        "one_hand_detections": one_hand_hits,
        "no_hand_skipped": no_hand_count,
        "corrupted_skipped": corrupted_count,
        "per_class": stats_per_class,
    }
    (out_dir / "static_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Update label_mapping.json cleanly keeping dynamic keys intact
    lmap_path = DATA_METADATA_DIR / "label_mapping.json"
    existing_lmap = json.loads(lmap_path.read_text(encoding="utf-8")) if lmap_path.exists() else {}
    existing_lmap["static_source"] = "realsign62"
    existing_lmap["static_class_names"] = class_names
    existing_lmap["static_label_to_index"] = lbl_to_idx
    lmap_path.write_text(json.dumps(existing_lmap, indent=2), encoding="utf-8")
    return summary
