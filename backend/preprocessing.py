"""
Landmark feature extraction, validation, incremental buffering, and multimodal-ready preprocessing.

Provides a canonical preprocessing pipeline shared identically by dataset preparation
(training) and real-time webcam inference, supporting:
  - single_hand mode: 21 landmarks x 3 coords = 63 features per frame
  - two_hands mode: Left (63) + Right (63) = 126 features per frame
  - future multimodal hooks for optional upper-body pose and facial expression features
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import numpy as np

from backend.config import (
    COORDS_PER_LANDMARK,
    DEFAULT_FEATURE_MODE,
    FACE_EXPRESSION_FEATURES,
    FEATURE_MODES,
    INTER_HAND_REL_FEATURES,
    MAX_CONSECUTIVE_NO_HAND_FRAMES,
    MULTIMODAL_FEATURES,
    NUM_FEATURES,
    NUM_HAND_LANDMARKS,
    POSE_FEATURES,
    SEQUENCE_LENGTH,
    TWO_HAND_FEATURES,
    TWO_HAND_REL_FEATURES,
)
from backend.multimodal_features import compute_inter_hand_features


@dataclass(frozen=True)
class FeatureSchema:
    """
    Describes the feature layout of a model or dataset, enabling future
    integration of upper-body pose and facial non-manual expression vectors.
    """

    feature_mode: str = DEFAULT_FEATURE_MODE
    hand_features: int = NUM_FEATURES
    pose_features: int = 0
    face_features: int = 0

    @property
    def total_features(self) -> int:
        return self.hand_features + self.pose_features + self.face_features

    @classmethod
    def from_mode(
        cls,
        feature_mode: str = DEFAULT_FEATURE_MODE,
        pose_features: int = 0,
        face_features: int = 0,
    ) -> "FeatureSchema":
        if feature_mode not in FEATURE_MODES:
            raise ValueError(
                f"Unknown feature_mode '{feature_mode}'. Choose from {list(FEATURE_MODES)}."
            )
        return cls(
            feature_mode=feature_mode,
            hand_features=FEATURE_MODES[feature_mode],
            pose_features=pose_features,
            face_features=face_features,
        )


def zero_landmarks_frame() -> np.ndarray:
    """Return a zeroed (21, 3) landmark frame when no hand is detected."""
    return np.zeros((NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK), dtype=np.float32)


def zero_two_hand_landmarks_frame() -> np.ndarray:
    """Return a zeroed (2, 21, 3) landmark frame for two-hand mode."""
    return np.zeros((2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK), dtype=np.float32)


def zero_feature_vector(feature_dim: int = NUM_FEATURES) -> np.ndarray:
    """Return a zeroed feature vector of `feature_dim` for missing-hand frames."""
    return np.zeros((feature_dim,), dtype=np.float32)


def extract_raw_landmarks_array(landmarks: Optional[np.ndarray]) -> np.ndarray:
    """Validate and coerce a single-hand (21, 3) landmark array into float32."""
    if landmarks is None:
        return zero_landmarks_frame()

    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.shape == (NUM_FEATURES,):
        arr = arr.reshape(NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)
    if arr.shape != (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        raise ValueError(
            f"Expected landmark shape ({NUM_HAND_LANDMARKS}, {COORDS_PER_LANDMARK}) "
            f"or ({NUM_FEATURES},), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Landmark coordinates contain NaN or infinite values.")
    return arr


def normalize_landmarks(landmarks: Optional[np.ndarray]) -> np.ndarray:
    """
    Normalize 21 (x, y, z) hand landmarks into a 63-D feature vector.

    Steps:
      1. If landmarks is None or all zeros (missing hand), return zero vector.
      2. Translate coordinates so the wrist (landmark index 0) is at (0, 0, 0).
      3. Divide by the maximum Euclidean distance from the wrist across all
         21 keypoints for scale invariance across hand sizes and camera distances.
      4. Flatten to shape (63,) with dtype float32.
    """
    if landmarks is None:
        return zero_feature_vector(NUM_FEATURES)

    coords = extract_raw_landmarks_array(landmarks).copy()
    if float(np.max(np.abs(coords))) < 1e-8:
        return zero_feature_vector(NUM_FEATURES)

    wrist = coords[0].copy()
    relative_coords = coords - wrist

    distances = np.linalg.norm(relative_coords, axis=1)
    max_distance = float(np.max(distances))
    if max_distance > 1e-6:
        normalized = relative_coords / max_distance
    else:
        normalized = relative_coords

    return normalized.reshape(-1).astype(np.float32)


def normalize_two_hand_landmarks(
    two_hand_landmarks: Optional[np.ndarray],
) -> np.ndarray:
    """
    Normalize two-hand landmarks of shape (2, 21, 3) [Left, Right] into a
    126-D vector by normalizing each hand independently around its wrist.
    """
    if two_hand_landmarks is None:
        return zero_feature_vector(TWO_HAND_FEATURES)

    arr = np.asarray(two_hand_landmarks, dtype=np.float32)
    if arr.shape == (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        # Promote single-hand (21, 3) cleanly into the Right-hand slot [63:126]
        left_vec = zero_feature_vector(NUM_FEATURES)
        right_vec = normalize_landmarks(arr)
        return np.concatenate([left_vec, right_vec], axis=0).astype(np.float32)

    if arr.shape != (2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        raise ValueError(
            f"Expected two-hand landmark shape (2, {NUM_HAND_LANDMARKS}, {COORDS_PER_LANDMARK}), "
            f"got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Two-hand landmark coordinates contain NaN or infinite values.")

    left_vec = normalize_landmarks(arr[0])
    right_vec = normalize_landmarks(arr[1])
    return np.concatenate([left_vec, right_vec], axis=0).astype(np.float32)


def normalize_two_hand_rel_landmarks(
    two_hand_landmarks: Optional[np.ndarray],
) -> np.ndarray:
    """
    Normalize two-hand landmarks into a 136-D vector:
      Left hand (63) + Right hand (63) + Inter-hand relational geometry (10).
    """
    hand_126 = normalize_two_hand_landmarks(two_hand_landmarks)
    rel_10 = compute_inter_hand_features(two_hand_landmarks)
    return np.concatenate([hand_126, rel_10], axis=0).astype(np.float32)


def compose_multimodal_frame(
    hand_vec: np.ndarray,
    pose_vec: Optional[np.ndarray] = None,
    face_vec: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compose canonical multimodal 176-D frame:
      hand/inter-hand vector (126 or 136) + upper-body pose (24) + facial non-manual (16).
    Missing auxiliary modalities are zero-padded deterministically to preserve dimensionality.
    """
    base = np.asarray(hand_vec, dtype=np.float32).reshape(-1)
    if len(base) == TWO_HAND_FEATURES:
        base = np.concatenate(
            [base, np.zeros((INTER_HAND_REL_FEATURES,), dtype=np.float32)],
            axis=0,
        )
    elif len(base) == NUM_FEATURES:
        base = np.concatenate(
            [
                np.zeros((NUM_FEATURES,), dtype=np.float32),
                base,
                np.zeros((INTER_HAND_REL_FEATURES,), dtype=np.float32),
            ],
            axis=0,
        )

    pose = (
        np.asarray(pose_vec, dtype=np.float32).reshape(-1)
        if pose_vec is not None
        else np.zeros((POSE_FEATURES,), dtype=np.float32)
    )
    face = (
        np.asarray(face_vec, dtype=np.float32).reshape(-1)
        if face_vec is not None
        else np.zeros((FACE_EXPRESSION_FEATURES,), dtype=np.float32)
    )
    return np.concatenate([base, pose, face], axis=0).astype(np.float32)


def resample_sequence_length(sequence: np.ndarray, target_length: int) -> np.ndarray:
    """Ensure a sequence has exact temporal length `target_length` using linear interpolation."""
    seq = np.asarray(sequence, dtype=np.float32)
    current_len = seq.shape[0]
    if current_len == target_length:
        return seq
    if current_len <= 0:
        raise ValueError("Cannot resample an empty sequence.")
    if current_len == 1:
        return np.repeat(seq, target_length, axis=0).astype(np.float32)

    indices = np.linspace(0, current_len - 1, num=target_length)
    left_i = np.floor(indices).astype(int)
    right_i = np.minimum(left_i + 1, current_len - 1)
    alpha = (indices - left_i).reshape((-1,) + (1,) * (seq.ndim - 1)).astype(np.float32)
    return ((1.0 - alpha) * seq[left_i] + alpha * seq[right_i]).astype(np.float32)


def preprocess_sequence(
    sequence: np.ndarray,
    expected_length: int = SEQUENCE_LENGTH,
    feature_mode: str = DEFAULT_FEATURE_MODE,
    is_already_normalized: Optional[bool] = None,
    pose_sequence: Optional[np.ndarray] = None,
    face_sequence: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Apply canonical preprocessing to a single gesture sequence across all modes:
      - single_hand (63-D)
      - two_hands (126-D)
      - two_hands_rel (136-D)
      - multimodal (176-D = 136 hand/rel + 24 pose + 16 face)
    """
    arr = np.asarray(sequence, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Sequence contains NaN or infinite values.")

    if arr.shape[0] != expected_length:
        arr = resample_sequence_length(arr, expected_length)

    pose_arr = None
    if pose_sequence is not None:
        pose_arr = np.asarray(pose_sequence, dtype=np.float32)
        if pose_arr.shape[0] != expected_length:
            pose_arr = resample_sequence_length(pose_arr, expected_length)

    face_arr = None
    if face_sequence is not None:
        face_arr = np.asarray(face_sequence, dtype=np.float32)
        if face_arr.shape[0] != expected_length:
            face_arr = resample_sequence_length(face_arr, expected_length)

    def _finalize_from_2h(two_hand_raw_frames: np.ndarray) -> np.ndarray:
        if feature_mode == "two_hands":
            return np.stack([normalize_two_hand_landmarks(f) for f in two_hand_raw_frames], axis=0).astype(np.float32)
        if feature_mode == "two_hands_rel":
            return np.stack([normalize_two_hand_rel_landmarks(f) for f in two_hand_raw_frames], axis=0).astype(np.float32)
        if feature_mode == "multimodal":
            frames_mm = []
            for t_idx, f in enumerate(two_hand_raw_frames):
                h_vec = normalize_two_hand_rel_landmarks(f)
                p_vec = pose_arr[t_idx] if pose_arr is not None else None
                fa_vec = face_arr[t_idx] if face_arr is not None else None
                frames_mm.append(compose_multimodal_frame(h_vec, pose_vec=p_vec, face_vec=fa_vec))
            return np.stack(frames_mm, axis=0).astype(np.float32)
        raise ValueError(f"Unsupported feature_mode '{feature_mode}'.")

    if arr.ndim == 4 and arr.shape[1:] == (2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        if feature_mode == "single_hand":
            frames = []
            for f in arr:
                chosen = f[1] if float(np.max(np.abs(f[1]))) > 1e-7 else f[0]
                frames.append(normalize_landmarks(chosen))
            return np.stack(frames, axis=0).astype(np.float32)
        return _finalize_from_2h(arr)

    if arr.ndim == 3 and arr.shape[1:] == (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
        if feature_mode == "single_hand":
            return np.stack([normalize_landmarks(f) for f in arr], axis=0).astype(np.float32)
        promoted = np.zeros((expected_length, 2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK), dtype=np.float32)
        promoted[:, 1] = arr
        return _finalize_from_2h(promoted)

    if arr.ndim == 2 and arr.shape[1] == NUM_FEATURES:
        if is_already_normalized:
            base = arr.astype(np.float32)
        else:
            base = np.stack(
                [normalize_landmarks(frame.reshape(NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)) for frame in arr],
                axis=0,
            ).astype(np.float32)
        if feature_mode == "single_hand":
            return base
        zeros = np.zeros_like(base)
        hand_126 = np.concatenate([zeros, base], axis=1).astype(np.float32)
        if feature_mode == "two_hands":
            return hand_126
        if feature_mode == "two_hands_rel":
            rel = np.zeros((expected_length, INTER_HAND_REL_FEATURES), dtype=np.float32)
            rel[:, 1] = (np.abs(base).sum(axis=1) > 1e-6).astype(np.float32)
            return np.concatenate([hand_126, rel], axis=1).astype(np.float32)
        return np.stack(
            [
                compose_multimodal_frame(
                    hand_126[t],
                    pose_vec=pose_arr[t] if pose_arr is not None else None,
                    face_vec=face_arr[t] if face_arr is not None else None,
                )
                for t in range(expected_length)
            ],
            axis=0,
        ).astype(np.float32)

    if arr.ndim == 2 and arr.shape[1] in (TWO_HAND_FEATURES, TWO_HAND_REL_FEATURES, MULTIMODAL_FEATURES):
        if feature_mode == "two_hands":
            base_2h = arr[:, :TWO_HAND_FEATURES]
            if is_already_normalized:
                return base_2h.astype(np.float32)
            return np.stack(
                [normalize_two_hand_landmarks(f.reshape(2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)) for f in base_2h],
                axis=0,
            ).astype(np.float32)
        if feature_mode == "two_hands_rel":
            if arr.shape[1] >= TWO_HAND_REL_FEATURES and is_already_normalized:
                return arr[:, :TWO_HAND_REL_FEATURES].astype(np.float32)
            return np.stack(
                [normalize_two_hand_rel_landmarks(f[:TWO_HAND_FEATURES].reshape(2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK)) for f in arr],
                axis=0,
            ).astype(np.float32)
        if feature_mode == "multimodal" and arr.shape[1] == MULTIMODAL_FEATURES and is_already_normalized:
            return arr.astype(np.float32)
        return np.stack(
            [
                compose_multimodal_frame(
                    arr[t, : min(arr.shape[1], TWO_HAND_REL_FEATURES)],
                    pose_vec=pose_arr[t] if pose_arr is not None else None,
                    face_vec=face_arr[t] if face_arr is not None else None,
                )
                for t in range(expected_length)
            ],
            axis=0,
        ).astype(np.float32)

    raise ValueError(
        f"Unsupported sequence shape {arr.shape} for mode '{feature_mode}'."
    )


class SequenceBuffer:
    """
    Incremental fixed-length temporal buffer that caches per-frame normalized vectors
    in O(1) as each frame arrives so real-time inference never re-normalizes older frames.
    """

    def __init__(
        self,
        sequence_length: int = SEQUENCE_LENGTH,
        max_no_hand_frames: int = MAX_CONSECUTIVE_NO_HAND_FRAMES,
        min_valid_ratio: float = 0.75,
        feature_mode: str = DEFAULT_FEATURE_MODE,
    ) -> None:
        self.sequence_length = sequence_length
        self.max_no_hand_frames = max_no_hand_frames
        self.min_valid_ratio = min_valid_ratio
        self.feature_mode = feature_mode if feature_mode in FEATURE_MODES else DEFAULT_FEATURE_MODE

        self._norm_frames_1h: Deque[np.ndarray] = deque(maxlen=sequence_length)
        self._norm_frames_2h: Deque[np.ndarray] = deque(maxlen=sequence_length)
        self._norm_frames_2h_rel: Deque[np.ndarray] = deque(maxlen=sequence_length)
        self._norm_frames_mm: Deque[np.ndarray] = deque(maxlen=sequence_length)
        self._hand_flags: Deque[bool] = deque(maxlen=sequence_length)
        self._consecutive_no_hand: int = 0
        self._latest_1h: np.ndarray = zero_feature_vector(NUM_FEATURES)
        self._latest_2h: np.ndarray = zero_feature_vector(TWO_HAND_FEATURES)

    def set_feature_mode(self, feature_mode: str) -> None:
        if feature_mode in FEATURE_MODES and feature_mode != self.feature_mode:
            self.feature_mode = feature_mode

    def reset(self) -> None:
        """Clear accumulated sequence frames."""
        self._norm_frames_1h.clear()
        self._norm_frames_2h.clear()
        self._norm_frames_2h_rel.clear()
        self._norm_frames_mm.clear()
        self._hand_flags.clear()
        self._consecutive_no_hand = 0
        self._latest_1h = zero_feature_vector(NUM_FEATURES)
        self._latest_2h = zero_feature_vector(TWO_HAND_FEATURES)

    def update(
        self,
        landmarks: Optional[np.ndarray],
        two_hand_landmarks: Optional[np.ndarray] = None,
        pose_vec: Optional[np.ndarray] = None,
        face_vec: Optional[np.ndarray] = None,
    ) -> Tuple[bool, np.ndarray]:
        """
        Update buffer incrementally with current frame landmarks.

        Returns:
            (hand_detected, current_normalized_vector_for_active_mode)
        """
        if landmarks is not None or two_hand_landmarks is not None:
            src_2h = two_hand_landmarks if two_hand_landmarks is not None else landmarks
            vec_1h = (
                normalize_landmarks(landmarks)
                if landmarks is not None
                else zero_feature_vector(NUM_FEATURES)
            )
            vec_2h = normalize_two_hand_landmarks(src_2h)
            vec_2h_rel = normalize_two_hand_rel_landmarks(src_2h)
            vec_mm = compose_multimodal_frame(vec_2h_rel, pose_vec=pose_vec, face_vec=face_vec)

            self._norm_frames_1h.append(vec_1h)
            self._norm_frames_2h.append(vec_2h)
            self._norm_frames_2h_rel.append(vec_2h_rel)
            self._norm_frames_mm.append(vec_mm)
            self._hand_flags.append(True)
            self._consecutive_no_hand = 0
            self._latest_1h = vec_1h
            self._latest_2h = vec_2h
            active_vec = (
                vec_mm if self.feature_mode == "multimodal"
                else vec_2h_rel if self.feature_mode == "two_hands_rel"
                else vec_2h if self.feature_mode == "two_hands"
                else vec_1h
            )
            return True, active_vec

        self._consecutive_no_hand += 1
        if self._consecutive_no_hand >= self.max_no_hand_frames:
            self.reset()
        else:
            self._norm_frames_1h.append(zero_feature_vector(NUM_FEATURES))
            self._norm_frames_2h.append(zero_feature_vector(TWO_HAND_FEATURES))
            self._norm_frames_2h_rel.append(zero_feature_vector(TWO_HAND_REL_FEATURES))
            self._norm_frames_mm.append(zero_feature_vector(MULTIMODAL_FEATURES))
            self._hand_flags.append(False)

        dim = FEATURE_MODES[self.feature_mode]
        return False, zero_feature_vector(dim)

    @property
    def current_length(self) -> int:
        return len(self._hand_flags)

    @property
    def valid_frame_count(self) -> int:
        return sum(1 for flag in self._hand_flags if flag)

    def is_ready(self, min_ready_frames: Optional[int] = None) -> bool:
        """Return True when the buffer holds enough consecutive valid frames for sequence inference."""
        target = (
            max(4, min(self.sequence_length, int(min_ready_frames)))
            if min_ready_frames is not None
            else self.sequence_length
        )
        cur_len = len(self._hand_flags)
        if cur_len < target:
            return False
        required_valid = int(np.ceil(cur_len * self.min_valid_ratio))
        return self.valid_frame_count >= required_valid and self._consecutive_no_hand == 0

    def get_sequence(
        self,
        feature_mode: Optional[str] = None,
        min_ready_frames: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """
        Return preprocessed sequence tensor of shape (1, sequence_length, F) directly
        from incrementally cached normalized vectors (interpolating smoothly when
        `min_ready_frames` is smaller than `sequence_length` at browser framerates).
        """
        if not self.is_ready(min_ready_frames=min_ready_frames):
            return None
        mode = feature_mode or self.feature_mode
        if mode == "multimodal":
            source = self._norm_frames_mm
        elif mode == "two_hands_rel":
            source = self._norm_frames_2h_rel
        elif mode == "two_hands":
            source = self._norm_frames_2h
        else:
            source = self._norm_frames_1h
        seq = np.stack(list(source), axis=0).astype(np.float32)
        if seq.shape[0] != self.sequence_length:
            seq = resample_sequence_length(seq, self.sequence_length)
        return np.expand_dims(seq, axis=0)
