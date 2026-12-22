"""
Phase 7 Milestone: Continuous Sign Recognition Prototype (Temporal Segmentation & Gloss Decoding).

Distinguishes clearly between three separate development milestones:
  1. Isolated Sign Recognition (Currently deployed on public Signa)
  2. Continuous Gloss Recognition (Temporal boundary segmentation + gloss sequence decoding; Beta)
  3. Full Grammatical ISL Translation (Requires continuous sentence corpora like ISL-CSLTR/iSign + Seq2Seq)

Do NOT confuse concatenated glosses (e.g., ["HELLO", "YES", "THANK_YOU"]) with grammatical
Indian Sign Language sentence translation.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from backend.preprocessing import resample_sequence_length
from backend.recognition import PredictionResult, SignRecognizer

MILESTONE_DEFINITIONS: List[Dict[str, str]] = [
    {
        "stage": "Milestone 1: Isolated Sign Recognition",
        "status": "Production Active",
        "description": "Recognizes discrete signs separated by brief rest pauses using fixed-window sequence models.",
    },
    {
        "stage": "Milestone 2: Continuous Sign Segmentation & Gloss Sequence",
        "status": "Research Prototype (Beta)",
        "description": "Detects temporal sign boundaries from landmark motion energy and aligns a chronological sequence of gloss tokens.",
    },
    {
        "stage": "Milestone 3: Grammatical ISL-to-English Translation",
        "status": "Planned (Requires Continuous Corpora)",
        "description": "Models non-manual markers, Topic-Comment syntax reordering, and continuous sentence pairs (e.g., ISL-CSLTR / iSign).",
    },
]


@dataclass
class SignSegment:
    """Segmented temporal slice of an active continuous signing stream."""

    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    peak_motion_energy: float
    features: np.ndarray  # Shape (T_seg, F)


@dataclass
class GlossToken:
    """Decoded gloss unit produced from a temporal sign boundary or sliding decoder."""

    gloss: str
    confidence: float
    start_time_s: float
    end_time_s: float
    frame_count: int
    probabilities: Dict[str, float] = field(default_factory=dict)


def compute_frame_motion_energy(
    prev_vec: Optional[np.ndarray],
    curr_vec: Optional[np.ndarray],
) -> float:
    """
    Compute mean L2 coordinate displacement per active coordinate between consecutive
    normalized landmark frames (zero when no hand is present).
    """
    if prev_vec is None or curr_vec is None:
        return 0.0
    p = np.asarray(prev_vec, dtype=np.float32).reshape(-1)
    c = np.asarray(curr_vec, dtype=np.float32).reshape(-1)
    if p.shape != c.shape or float(np.max(np.abs(c))) <= 1e-6:
        return 0.0
    diff = c - p
    return float(np.sqrt(np.mean(diff * diff)))


def collapse_gloss_stream(
    raw_tokens: List[Tuple[str, float]],
    blank_token: str = "_BLANK_",
    min_confidence: float = 0.60,
) -> List[str]:
    """
    Greedy CTC-style collapse over sequential frame/window gloss predictions:
      1. Drop low-confidence / blank predictions (`blank_token` resets repeat guard).
      2. Collapse repeated adjacent identical glosses separated without a blank boundary.
    """
    collapsed: List[str] = []
    prev_raw: Optional[str] = None
    for label, conf in raw_tokens:
        if conf < min_confidence or not label or label == blank_token:
            prev_raw = blank_token
            continue
        if label != prev_raw:
            collapsed.append(label)
            prev_raw = label
    return collapsed


def compute_gloss_word_error_rate(reference: List[str], hypothesis: List[str]) -> float:
    """
    Compute standard Levenshtein Word Error Rate (WER) between ground-truth gloss list
    and decoded continuous gloss sequence.
    """
    n = len(reference)
    if n == 0:
        return 0.0 if not hypothesis else 1.0
    m = len(hypothesis)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )
    return round(float(dp[n, m] / n), 4)


class ContinuousSignSegmenter:
    """
    Temporal sign-boundary detector driven by normalized landmark motion energy,
    static-hold hand presence, and pause/hand-drop hysteresis.
    """

    def __init__(
        self,
        motion_start_threshold: float = 0.005,
        motion_idle_threshold: float = 0.002,
        min_segment_frames: int = 12,
        max_segment_frames: int = 55,
        pause_gap_frames: int = 6,
    ) -> None:
        self.motion_start_threshold = motion_start_threshold
        self.motion_idle_threshold = motion_idle_threshold
        self.min_segment_frames = min_segment_frames
        self.max_segment_frames = max_segment_frames
        self.pause_gap_frames = pause_gap_frames
        self.reset()

    def reset(self) -> None:
        self._frame_idx: int = 0
        self._prev_vec: Optional[np.ndarray] = None
        self._energy_smooth: Deque[float] = deque(maxlen=4)
        self._in_segment: bool = False
        self._low_motion_streak: int = 0
        self._no_hand_streak: int = 0
        self._active_frames: List[np.ndarray] = []
        self._active_start_frame: int = 0
        self._active_start_time: float = 0.0
        self._peak_energy: float = 0.0
        self.state_label: str = "IDLE"

    def step(
        self,
        feature_vec: Optional[np.ndarray],
        hand_detected: bool,
        timestamp_s: float,
    ) -> Optional[SignSegment]:
        """Advance segmenter by one frame and emit a SignSegment whenever a sign boundary closes."""
        self._frame_idx += 1
        emitted: Optional[SignSegment] = None

        energy = 0.0
        if hand_detected and feature_vec is not None:
            energy = compute_frame_motion_energy(self._prev_vec, feature_vec)
            self._prev_vec = np.asarray(feature_vec, dtype=np.float32).copy()
        else:
            self._prev_vec = None

        self._energy_smooth.append(energy)
        avg_energy = float(np.mean(self._energy_smooth))

        if not self._in_segment:
            if hand_detected and (avg_energy >= self.motion_start_threshold or len(self._energy_smooth) >= 2):
                self._in_segment = True
                self._low_motion_streak = 0
                self._no_hand_streak = 0
                self._active_frames = [np.asarray(feature_vec, dtype=np.float32)]
                self._active_start_frame = self._frame_idx
                self._active_start_time = timestamp_s
                self._peak_energy = avg_energy
                self.state_label = "SIGNING"
            else:
                self.state_label = "IDLE" if hand_detected else "NO_HAND"
            return None

        # Inside an active signing segment
        self._peak_energy = max(self._peak_energy, avg_energy)
        if hand_detected and feature_vec is not None:
            self._active_frames.append(np.asarray(feature_vec, dtype=np.float32))
            self._no_hand_streak = 0
            if avg_energy < self.motion_idle_threshold:
                self._low_motion_streak += 1
            else:
                self._low_motion_streak = 0
        else:
            self._no_hand_streak += 1
            self._low_motion_streak += 2

        reached_max = len(self._active_frames) >= self.max_segment_frames
        reached_hand_drop = self._no_hand_streak >= max(2, self.pause_gap_frames // 2)
        reached_pause = (
            self._low_motion_streak >= max(self.pause_gap_frames, 12)
            and len(self._active_frames) >= self.min_segment_frames
        )

        if reached_max or reached_hand_drop or reached_pause:
            if len(self._active_frames) >= self.min_segment_frames:
                seg_arr = np.stack(self._active_frames, axis=0).astype(np.float32)
                emitted = SignSegment(
                    start_frame=self._active_start_frame,
                    end_frame=self._frame_idx,
                    start_time_s=self._active_start_time,
                    end_time_s=timestamp_s,
                    peak_motion_energy=round(self._peak_energy, 5),
                    features=seg_arr,
                )
            self._in_segment = False
            self._active_frames = []
            self._low_motion_streak = 0
            self._no_hand_streak = 0
            self._peak_energy = 0.0
            self.state_label = "BOUNDARY_PAUSE"
        else:
            self.state_label = "SIGNING"

        return emitted

    def flush(self, timestamp_s: float) -> Optional[SignSegment]:
        """Finalize any remaining buffered segment at stream end."""
        if not self._in_segment or len(self._active_frames) < self.min_segment_frames:
            self._in_segment = False
            self._active_frames = []
            return None
        seg = SignSegment(
            start_frame=self._active_start_frame,
            end_frame=self._frame_idx,
            start_time_s=self._active_start_time,
            end_time_s=timestamp_s,
            peak_motion_energy=round(self._peak_energy, 5),
            features=np.stack(self._active_frames, axis=0).astype(np.float32),
        )
        self._in_segment = False
        self._active_frames = []
        return seg


class ContinuousGlossDecoder:
    """
    Combines motion-energy boundary segmentation with SignRecognizer classification
    to decode discrete gloss sequences from continuous frame streams.
    """

    def __init__(
        self,
        recognizer: SignRecognizer,
        confidence_threshold: float = 0.68,
        min_segment_frames: int = 12,
        pause_gap_frames: int = 6,
    ) -> None:
        self.recognizer = recognizer
        self.confidence_threshold = confidence_threshold
        self.segmenter = ContinuousSignSegmenter(
            min_segment_frames=min_segment_frames,
            pause_gap_frames=pause_gap_frames,
        )
        self.tokens: List[GlossToken] = []

    def reset(self) -> None:
        self.segmenter.reset()
        self.tokens.clear()

    def process_sequence_stream(
        self,
        feature_stream: np.ndarray,
        fps: float = 30.0,
        hand_flags: Optional[List[bool]] = None,
    ) -> Dict[str, Any]:
        """
        Process a continuous normalized feature stream `(T_total, F)` and emit
        chronological gloss tokens, raw segments, and collapsed gloss list.
        """
        self.reset()
        arr = np.asarray(feature_stream, dtype=np.float32)
        if arr.ndim != 2 or len(arr) == 0:
            return {"tokens": [], "gloss_sequence": [], "segment_count": 0}

        if not self.recognizer.is_model_available:
            return {
                "tokens": [],
                "gloss_sequence": [],
                "segment_count": 0,
                "error": "Active trained model unavailable.",
            }

        expected_f = self.recognizer.expected_features
        expected_t = self.recognizer.expected_seq_len
        if arr.shape[1] != expected_f:
            return {
                "tokens": [],
                "gloss_sequence": [],
                "segment_count": 0,
                "error": f"Stream feature width {arr.shape[1]} != model expected {expected_f}.",
            }

        segments: List[SignSegment] = []
        for idx, vec in enumerate(arr):
            present = (
                bool(hand_flags[idx])
                if hand_flags is not None and idx < len(hand_flags)
                else float(np.max(np.abs(vec))) > 1e-6
            )
            seg = self.segmenter.step(vec, present, idx / max(1.0, fps))
            if seg is not None:
                segments.append(seg)
        tail = self.segmenter.flush(len(arr) / max(1.0, fps))
        if tail is not None:
            segments.append(tail)

        raw_pairs: List[Tuple[str, float]] = []
        for seg in segments:
            resampled = resample_sequence_length(seg.features, expected_t)
            pred: PredictionResult = self.recognizer.predict_sequence(
                resampled,
                is_already_normalized=True,
            )
            label = pred.predicted_label or "_BLANK_"
            raw_pairs.append((label, pred.confidence))
            if pred.predicted_label and pred.confidence >= self.confidence_threshold:
                self.tokens.append(
                    GlossToken(
                        gloss=pred.predicted_label,
                        confidence=round(float(pred.confidence), 4),
                        start_time_s=round(seg.start_time_s, 2),
                        end_time_s=round(seg.end_time_s, 2),
                        frame_count=int(len(seg.features)),
                        probabilities=pred.probabilities,
                    )
                )

        collapsed = collapse_gloss_stream(
            raw_pairs,
            min_confidence=self.confidence_threshold,
        )
        return {
            "tokens": self.tokens,
            "gloss_sequence": collapsed,
            "segment_count": len(segments),
        }


def build_continuous_ctc_prototype(
    num_gloss_classes: int,
    num_features: int,
    hidden_units: int = 96,
):
    """
    Research-ready Temporal 1D-CNN + BiGRU frame-wise encoder outputting `num_gloss_classes + 1`
    logits (where final index is CTC blank) for future continuous sentence corpora
    such as ISL-CSLTR or iSign.
    """
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(None, num_features), name="continuous_landmark_stream")
    x = tf.keras.layers.LayerNormalization(name="stream_norm")(inputs)
    x = tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu", name="temporal_conv_1")(x)
    x = tf.keras.layers.Dropout(0.2, name="temporal_drop_1")(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(hidden_units, return_sequences=True, dropout=0.2),
        name="ctc_bigru",
    )(x)
    outputs = tf.keras.layers.Dense(
        num_gloss_classes + 1,
        activation="softmax",
        name="ctc_gloss_probabilities",
    )(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="signa_continuous_ctc_encoder")
