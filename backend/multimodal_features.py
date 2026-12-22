"""
Multimodal landmark feature extraction & geometry normalization for Signa (Phase 4).

Supports:
  1. Single-hand (63-D) and Two-hand (126-D) handshape vectors
  2. Inter-hand relative spatial geometry (10-D -> 136-D `two_hands_rel`)
  3. Upper-body pose landmarks (24-D via MediaPipe PoseLandmarker Tasks API)
  4. Facial non-manual expressions & head orientation cues (16-D via MediaPipe FaceLandmarker)
  5. Complete 176-D multimodal fusion + missing-modality zero masking + static feature pooling
"""

from pathlib import Path
import threading
import time
from typing import Optional
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from backend.config import (
    COORDS_PER_LANDMARK,
    FACE_EXPRESSION_FEATURES,
    FACE_LANDMARKER_TASK_FILE,
    INTER_HAND_REL_FEATURES,
    MODEL_DIR,
    NUM_HAND_LANDMARKS,
    POSE_FEATURES,
    POSE_LANDMARKER_TASK_FILE,
)

POSE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# 8 upper-body MediaPipe Pose indices: nose, L ear, L shoulder, R shoulder, L elbow, R elbow, L wrist, R wrist
_UPPER_BODY_POSE_INDICES = (0, 7, 11, 12, 13, 14, 15, 16)


def compute_inter_hand_features(
    two_hand_landmarks: Optional[np.ndarray],
) -> np.ndarray:
    """
    Compute 10-D translation/scale-invariant relational geometry between Left and Right hands:
      [0] left_active (0/1)
      [1] right_active (0/1)
      [2:5] normalized (right_wrist - left_wrist) xyz vector when both hands active
      [5] normalized wrist-to-wrist Euclidean distance
      [6] normalized palm-centroid-to-palm-centroid distance
      [7] normalized index-tip (lm 8) to index-tip distance
      [8] relative wrist vertical delta (left_y - right_y)
      [9] hand-span ratio (left_span / max(right_span, eps)) clipped cleanly
    Returns zeros of shape (10,) when 0 hands are present.
    """
    out = np.zeros((INTER_HAND_REL_FEATURES,), dtype=np.float32)
    if two_hand_landmarks is None:
        return out

    arr = np.asarray(two_hand_landmarks, dtype=np.float32)
    if arr.shape == (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        active = float(np.max(np.abs(arr))) > 1e-7
        out[1] = 1.0 if active else 0.0
        return out

    if arr.shape != (2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        return out

    left = arr[0]
    right = arr[1]
    left_active = float(np.max(np.abs(left))) > 1e-7
    right_active = float(np.max(np.abs(right))) > 1e-7
    out[0] = 1.0 if left_active else 0.0
    out[1] = 1.0 if right_active else 0.0

    if not (left_active and right_active):
        return out

    left_wrist = left[0]
    right_wrist = right[0]
    left_span = float(np.max(np.linalg.norm(left - left_wrist, axis=1)))
    right_span = float(np.max(np.linalg.norm(right - right_wrist, axis=1)))
    scale = max((left_span + right_span) * 0.5, 1e-3)

    wrist_delta = (right_wrist - left_wrist) / scale
    left_palm = np.mean(left[[0, 5, 9, 13, 17]], axis=0)
    right_palm = np.mean(right[[0, 5, 9, 13, 17]], axis=0)

    out[2:5] = np.clip(wrist_delta, -10.0, 10.0)
    out[5] = float(np.clip(np.linalg.norm(right_wrist - left_wrist) / scale, 0.0, 15.0))
    out[6] = float(np.clip(np.linalg.norm(right_palm - left_palm) / scale, 0.0, 15.0))
    out[7] = float(np.clip(np.linalg.norm(right[8] - left[8]) / scale, 0.0, 15.0))
    out[8] = float(np.clip((left_wrist[1] - right_wrist[1]) / scale, -10.0, 10.0))
    out[9] = float(np.clip(left_span / max(right_span, 1e-3), 0.1, 4.0))
    return out


def normalize_pose_landmarks(
    pose_landmarks: Optional[np.ndarray],
) -> np.ndarray:
    """
    Normalize 33 MediaPipe Pose landmarks into a compact 24-D upper-body vector
    centered at the mid-shoulder point and scaled by shoulder width.
    """
    out = np.zeros((POSE_FEATURES,), dtype=np.float32)
    if pose_landmarks is None:
        return out

    arr = np.asarray(pose_landmarks, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 17 or arr.shape[1] < 3:
        return out
    if float(np.max(np.abs(arr[:, :3]))) < 1e-7 or not np.all(np.isfinite(arr[:, :3])):
        return out

    left_sh = arr[11, :3]
    right_sh = arr[12, :3]
    mid_shoulder = 0.5 * (left_sh + right_sh)
    shoulder_width = float(np.linalg.norm(left_sh - right_sh))
    scale = shoulder_width if shoulder_width > 1e-4 else 0.25

    selected = arr[list(_UPPER_BODY_POSE_INDICES), :3]
    normalized = (selected - mid_shoulder) / scale
    return np.clip(normalized.reshape(-1), -6.0, 6.0).astype(np.float32)


def normalize_face_landmarks(
    face_landmarks: Optional[np.ndarray],
) -> np.ndarray:
    """
    Extract a 16-D non-manual facial expression and head orientation vector
    from MediaPipe 468/478-point FaceLandmarker coordinates.
    Invariant to head translation and camera distance via inter-ocular normalization.
    """
    out = np.zeros((FACE_EXPRESSION_FEATURES,), dtype=np.float32)
    if face_landmarks is None:
        return out

    arr = np.asarray(face_landmarks, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 387 or arr.shape[1] < 3:
        return out
    if float(np.max(np.abs(arr[:, :3]))) < 1e-7 or not np.all(np.isfinite(arr[:, :3])):
        return out

    pts = arr[:, :3]
    left_eye_outer = pts[33]
    right_eye_outer = pts[263]
    eye_mid = 0.5 * (left_eye_outer + right_eye_outer)
    inter_ocular = float(np.linalg.norm(left_eye_outer - right_eye_outer))
    if inter_ocular <= 1e-5:
        return out

    nose = pts[1]
    chin = pts[152]
    upper_lip = pts[13]
    lower_lip = pts[14]
    mouth_left = pts[61]
    mouth_right = pts[291]
    left_brow = pts[105]
    left_eye_top = pts[159]
    left_eye_bot = pts[145]
    right_brow = pts[334]
    right_eye_top = pts[386]
    right_eye_bot = pts[374]

    out[0:3] = np.clip((nose - eye_mid) / inter_ocular, -3.0, 3.0)
    out[3] = float(np.clip((chin[1] - nose[1]) / inter_ocular, -3.0, 3.0))
    out[4] = float(np.clip((chin[2] - nose[2]) / inter_ocular, -3.0, 3.0))
    out[5] = float(np.clip(np.linalg.norm(lower_lip - upper_lip) / inter_ocular, 0.0, 2.0))
    out[6] = float(np.clip(np.linalg.norm(mouth_right - mouth_left) / inter_ocular, 0.0, 3.0))
    out[7] = float(np.clip((left_eye_top[1] - left_brow[1]) / inter_ocular, -1.5, 1.5))
    out[8] = float(np.clip((right_eye_top[1] - right_brow[1]) / inter_ocular, -1.5, 1.5))
    out[9] = float(np.clip(np.linalg.norm(left_eye_top - left_eye_bot) / inter_ocular, 0.0, 1.0))
    out[10] = float(np.clip(np.linalg.norm(right_eye_top - right_eye_bot) / inter_ocular, 0.0, 1.0))

    mouth_center_y = 0.5 * (upper_lip[1] + lower_lip[1])
    out[11] = float(np.clip((mouth_center_y - mouth_left[1]) / inter_ocular, -1.5, 1.5))
    out[12] = float(np.clip((mouth_center_y - mouth_right[1]) / inter_ocular, -1.5, 1.5))

    # Geometric head orientation proxies: yaw (nose x vs eye mid), pitch (nose y), roll (eye tilt)
    out[13] = float(np.clip((nose[0] - eye_mid[0]) / inter_ocular, -2.0, 2.0))
    out[14] = float(np.clip((nose[1] - eye_mid[1]) / inter_ocular, -2.0, 2.0))
    out[15] = float(np.clip((right_eye_outer[1] - left_eye_outer[1]) / inter_ocular, -2.0, 2.0))
    return out


def extract_static_feature_vector(sequence: np.ndarray) -> np.ndarray:
    """
    Collapse a temporal sequence (T, F) into a compact 2*F static posture representation
    combining mean valid-frame pose and peak/center-frame geometry.
    """
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim == 1:
        return np.concatenate([arr, np.zeros_like(arr)], axis=0).astype(np.float32)
    valid_mask = np.abs(arr).sum(axis=1) > 1e-6
    valid = arr[valid_mask] if np.any(valid_mask) else arr
    mean_vec = np.mean(valid, axis=0)
    center_vec = valid[len(valid) // 2]
    return np.concatenate([mean_vec, center_vec], axis=0).astype(np.float32)


class MultimodalExtractor:
    """
    Optional upper-body Pose + Face landmark extractor using MediaPipe Tasks API.
    Lazily initialized only when multimodal cues are requested so hand-only CPU
    mode incurs zero overhead.
    """

    def __init__(
        self,
        enable_pose: bool = False,
        enable_face: bool = False,
        auto_download: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._pose_landmarker = None
        self._face_landmarker = None
        self._last_ts_ms = 0
        self.init_warnings: list[str] = []

        if enable_pose:
            self._init_pose(auto_download=auto_download)
        if enable_face:
            self._init_face(auto_download=auto_download)

    def _ensure_model(self, path: Path, url: str) -> Optional[Path]:
        if path.exists():
            return path
        try:
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, str(path))
            return path
        except Exception as exc:
            self.init_warnings.append(f"Could not load {path.name} ({exc}); falling back to zeros.")
            return None

    def _init_pose(self, auto_download: bool) -> None:
        model_path = (
            self._ensure_model(POSE_LANDMARKER_TASK_FILE, POSE_LANDMARKER_MODEL_URL)
            if auto_download
            else (POSE_LANDMARKER_TASK_FILE if POSE_LANDMARKER_TASK_FILE.exists() else None)
        )
        if model_path is None:
            return
        try:
            options = mp_vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
            )
            self._pose_landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        except Exception as exc:
            self.init_warnings.append(f"PoseLandmarker unavailable ({exc}).")
            self._pose_landmarker = None

    def _init_face(self, auto_download: bool) -> None:
        model_path = (
            self._ensure_model(FACE_LANDMARKER_TASK_FILE, FACE_LANDMARKER_MODEL_URL)
            if auto_download
            else (FACE_LANDMARKER_TASK_FILE if FACE_LANDMARKER_TASK_FILE.exists() else None)
        )
        if model_path is None:
            return
        try:
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
            )
            self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            self.init_warnings.append(f"FaceLandmarker unavailable ({exc}).")
            self._face_landmarker = None

    def _next_timestamp_ms(self) -> int:
        now_ms = int(time.monotonic() * 1000)
        ts = max(self._last_ts_ms + 1, now_ms)
        self._last_ts_ms = ts
        return ts

    def extract_aux_vectors(self, rgb_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (pose_vec_24, face_vec_16) for a contiguous RGB image."""
        pose_vec = np.zeros((POSE_FEATURES,), dtype=np.float32)
        face_vec = np.zeros((FACE_EXPRESSION_FEATURES,), dtype=np.float32)
        if self._pose_landmarker is None and self._face_landmarker is None:
            return pose_vec, face_vec

        with self._lock:
            ts = self._next_timestamp_ms()
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
            if self._pose_landmarker is not None:
                res_p = self._pose_landmarker.detect_for_video(mp_image, ts)
                if res_p.pose_landmarks:
                    coords = np.array(
                        [[lm.x, lm.y, lm.z] for lm in res_p.pose_landmarks[0]],
                        dtype=np.float32,
                    )
                    pose_vec = normalize_pose_landmarks(coords)
            if self._face_landmarker is not None:
                res_f = self._face_landmarker.detect_for_video(mp_image, ts)
                if res_f.face_landmarks:
                    coords = np.array(
                        [[lm.x, lm.y, lm.z] for lm in res_f.face_landmarks[0]],
                        dtype=np.float32,
                    )
                    face_vec = normalize_face_landmarks(coords)

        return pose_vec, face_vec

    def close(self) -> None:
        with self._lock:
            if self._pose_landmarker is not None:
                try:
                    self._pose_landmarker.close()
                except Exception:
                    pass
                self._pose_landmarker = None
            if self._face_landmarker is not None:
                try:
                    self._face_landmarker.close()
                except Exception:
                    pass
                self._face_landmarker = None
