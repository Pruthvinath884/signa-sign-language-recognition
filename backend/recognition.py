"""
Real-time GRU gesture recognition engine and rolling-window probability smoother.

Compiles a fixed-signature TensorFlow inference graph at model load time to
eliminate eager-mode Python overhead in real-time loops, supports both single-hand (63)
and two-hand (126) models, and never fabricates predictions when no model exists.
"""

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from backend.config import (
    COORDS_PER_LANDMARK,
    DEFAULT_FEATURE_MODE,
    DEFAULT_SMOOTHING_WINDOW,
    LABEL_MAP_FILE,
    MODEL_FILE,
    MULTIMODAL_FEATURES,
    NUM_FEATURES,
    NUM_HAND_LANDMARKS,
    SEQUENCE_LENGTH,
    TRAINING_METRICS_FILE,
    TWO_HAND_FEATURES,
    TWO_HAND_REL_FEATURES,
    is_reject_label,
)
from backend.preprocessing import preprocess_sequence

UNTRAINED_STATUS_MESSAGE = "Model not trained – collect data and train the model"


@dataclass
class PredictionResult:
    """Structured output returned by SignRecognizer.predict_sequence()."""

    is_model_ready: bool
    predicted_label: Optional[str] = None
    confidence: float = 0.0
    top2_confidence: float = 0.0
    margin: float = 0.0
    probabilities: Dict[str, float] = field(default_factory=dict)
    status_message: str = UNTRAINED_STATUS_MESSAGE


class PredictionSmoother:
    """
    Rolling-window probability averager over recent inference outputs to suppress
    transient single-tick noise before temporal stability checks.
    """

    def __init__(self, window_size: int = DEFAULT_SMOOTHING_WINDOW) -> None:
        self.window_size = max(1, int(window_size))
        self._window: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self._class_names: List[str] = []

    def configure(self, window_size: int) -> None:
        size = max(1, int(window_size))
        if size != self.window_size:
            self.window_size = size
            recent = list(self._window)[-size:]
            self._window = deque(recent, maxlen=size)

    def reset(self) -> None:
        self._window.clear()

    def update(
        self,
        probabilities: Dict[str, float],
        class_names: List[str],
    ) -> Tuple[Optional[str], float, Dict[str, float]]:
        """
        Add a probability distribution to the rolling window and return:
          (smoothed_top_label, smoothed_confidence, smoothed_prob_dict)
        """
        if not probabilities or not class_names:
            return None, 0.0, {}

        if class_names != self._class_names:
            self._class_names = list(class_names)
            self._window.clear()

        vec = np.array([float(probabilities.get(name, 0.0)) for name in class_names], dtype=np.float32)
        self._window.append(vec)

        mean_vec = np.mean(np.stack(list(self._window), axis=0), axis=0)
        best_idx = int(np.argmax(mean_vec))
        smoothed_dict = {name: float(mean_vec[idx]) for idx, name in enumerate(class_names)}
        return class_names[best_idx], float(mean_vec[best_idx]), smoothed_dict


class SignRecognizer:
    """Manages GRU model loading, TensorFlow graph compilation, and sequence inference."""

    def __init__(
        self,
        model_path: Path = MODEL_FILE,
        label_map_path: Path = LABEL_MAP_FILE,
        metrics_path: Path = TRAINING_METRICS_FILE,
        static_model_path: Optional[Path] = None,
        static_label_map_path: Optional[Path] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.label_map_path = Path(label_map_path)
        self.metrics_path = Path(metrics_path)
        self.static_model_path = Path(static_model_path) if static_model_path else (self.model_path.parent / "static_sign_model.keras")
        self.static_label_map_path = Path(static_label_map_path) if static_label_map_path else (self.label_map_path.parent / "static_label_map.json")
        self._lock = threading.RLock()
        self._model = None
        self._compiled_infer = None
        self._static_model = None
        self._static_compiled_infer = None
        self.static_class_names: List[str] = []
        self.static_expected_features: int = TWO_HAND_REL_FEATURES
        self.class_names: List[str] = []
        self.expected_seq_len: int = SEQUENCE_LENGTH
        self.expected_features: int = NUM_FEATURES
        self.feature_mode: str = DEFAULT_FEATURE_MODE
        self.architecture: str = "gru"
        self.model_version: str = "active"
        self.load_error: str = ""
        self.trained_at: Optional[str] = None
        self._loaded_mtime: float = 0.0
        self._static_loaded_mtime: float = 0.0

        self.refresh_model_state()

    @property
    def is_model_available(self) -> bool:
        return self._model is not None and len(self.class_names) >= 2

    @property
    def is_static_branch_available(self) -> bool:
        return self._static_model is not None and len(self.static_class_names) >= 2

    def all_supported_classes(self) -> List[str]:
        """Return unique combined vocabulary across active Dynamic GRU and Static branch."""
        combined = [cls for cls in self.class_names if not is_reject_label(cls)]
        for cls in self.static_class_names:
            if not is_reject_label(cls) and cls not in combined:
                combined.append(cls)
        return combined

    def sync_with_disk(self) -> bool:
        """Hot-reload dynamic and/or static models only if label_map files changed on disk."""
        dyn_changed = False
        if not self.label_map_path.exists():
            dyn_changed = self.is_model_available
        else:
            try:
                dyn_changed = abs(float(self.label_map_path.stat().st_mtime) - self._loaded_mtime) > 1e-4 or not self.is_model_available
            except OSError:
                dyn_changed = False

        stat_changed = False
        if self.static_label_map_path.exists():
            try:
                stat_changed = abs(float(self.static_label_map_path.stat().st_mtime) - self._static_loaded_mtime) > 1e-4 or not self.is_static_branch_available
            except OSError:
                stat_changed = False
        elif self.is_static_branch_available:
            stat_changed = True

        if dyn_changed or stat_changed:
            return self.refresh_model_state()
        return self.is_model_available

    def refresh_model_state(self) -> bool:
        """
        Inspect disk for trained model artifacts, load the Keras classifier,
        compile a fixed-signature TensorFlow inference function, and warm it up once.
        """
        with self._lock:
            self._model = None
            self._compiled_infer = None
            self.class_names = []
            self.load_error = ""
            self.trained_at = None

            if not self.model_path.exists() or not self.label_map_path.exists():
                self._loaded_mtime = 0.0
                return False

            try:
                self._loaded_mtime = float(self.label_map_path.stat().st_mtime)
                label_data = json.loads(self.label_map_path.read_text(encoding="utf-8"))
                class_names = label_data.get("class_names", [])
                if not isinstance(class_names, list) or len(class_names) < 2:
                    self.load_error = "Invalid label_map.json: at least 2 gesture classes required."
                    return False

                import tensorflow as tf

                model = tf.keras.models.load_model(self.model_path)
                seq_len = int(label_data.get("sequence_length", SEQUENCE_LENGTH))
                n_feat = int(label_data.get("num_features", NUM_FEATURES))
                if n_feat == MULTIMODAL_FEATURES:
                    inferred_mode = "multimodal"
                elif n_feat == TWO_HAND_REL_FEATURES:
                    inferred_mode = "two_hands_rel"
                elif n_feat == TWO_HAND_FEATURES:
                    inferred_mode = "two_hands"
                else:
                    inferred_mode = "single_hand"
                feat_mode = str(label_data.get("feature_mode", inferred_mode))

                # Pre-compile TensorFlow graph with fixed input signature for low-latency CPU inference
                @tf.function(
                    input_signature=[
                        tf.TensorSpec(shape=(1, seq_len, n_feat), dtype=tf.float32)
                    ],
                    autograph=False,
                )
                def _infer_fn(x: tf.Tensor) -> tf.Tensor:
                    return model(x, training=False)

                # Single warmup pass so live frames incur zero graph tracing latency
                _ = _infer_fn(tf.zeros((1, seq_len, n_feat), dtype=tf.float32))

                self._model = model
                self._compiled_infer = _infer_fn
                self.class_names = [str(c) for c in class_names]
                self.expected_seq_len = seq_len
                self.expected_features = n_feat
                self.feature_mode = feat_mode
                self.architecture = str(label_data.get("architecture", "gru"))
                self.model_version = str(label_data.get("version_id", "active"))
                self.trained_at = label_data.get("trained_at")
                self._refresh_static_branch(tf)
                return True
            except Exception as exc:
                self._model = None
                self._compiled_infer = None
                self.load_error = f"Failed to load saved model: {exc}"
                return False

    def _refresh_static_branch(self, tf_mod: Any) -> None:
        """Load optional Static Classifier Branch (`static_sign_model.keras`) if deployed."""
        self._static_model = None
        self._static_compiled_infer = None
        self.static_class_names = []
        self._static_loaded_mtime = 0.0
        if not self.static_model_path.exists() or not self.static_label_map_path.exists():
            return
        try:
            self._static_loaded_mtime = float(self.static_label_map_path.stat().st_mtime)
            s_map = json.loads(self.static_label_map_path.read_text(encoding="utf-8"))
            s_classes = [str(c) for c in s_map.get("class_names", [])]
            if len(s_classes) < 2:
                return
            s_feat = int(s_map.get("num_features", TWO_HAND_REL_FEATURES))
            s_model = tf_mod.keras.models.load_model(self.static_model_path)

            @tf_mod.function(
                input_signature=[tf_mod.TensorSpec(shape=(1, s_feat), dtype=tf_mod.float32)],
                autograph=False,
            )
            def _static_fn(x: Any) -> Any:
                return s_model(x, training=False)

            _ = _static_fn(tf_mod.zeros((1, s_feat), dtype=tf_mod.float32))
            self._static_model = s_model
            self._static_compiled_infer = _static_fn
            self.static_class_names = s_classes
            self.static_expected_features = s_feat
        except Exception:
            self._static_model = None
            self._static_compiled_infer = None
            self.static_class_names = []

    def get_status_summary(self) -> Dict[str, Any]:
        """Return metadata about the current model readiness, feature schema, and saved metrics."""
        metrics: Optional[Dict[str, Any]] = None
        if self.metrics_path.exists():
            try:
                metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception:
                metrics = None

        dyn_real = [c for c in self.class_names if not is_reject_label(c)]
        stat_real = [c for c in self.static_class_names if not is_reject_label(c)]
        if self.is_model_available:
            status_msg = (
                f"Trained {self.architecture.upper()} model loaded ({len(dyn_real)} dynamic classes"
                + (f", +{len(stat_real)} static" if self.is_static_branch_available else "")
                + ")."
            )
        elif self.load_error:
            status_msg = self.load_error
        else:
            status_msg = UNTRAINED_STATUS_MESSAGE

        return {
            "ready": self.is_model_available,
            "status_message": status_msg,
            "class_names": dyn_real,
            "static_class_names": stat_real,
            "static_branch_ready": self.is_static_branch_available,
            "all_supported_classes": self.all_supported_classes(),
            "expected_seq_len": self.expected_seq_len,
            "expected_features": self.expected_features,
            "feature_mode": self.feature_mode,
            "architecture": self.architecture,
            "model_version": self.model_version,
            "trained_at": self.trained_at,
            "model_path": str(self.model_path),
            "metrics": metrics,
        }

    def predict_sequence(
        self,
        sequence: Optional[np.ndarray],
        is_already_normalized: Optional[bool] = None,
    ) -> PredictionResult:
        """
        Run compiled GRU inference on a single gesture sequence.

        Fast path: accepts pre-normalized shape (1, sequence_length, expected_features)
        directly from SequenceBuffer.get_sequence(). Also supports raw (T, 21, 3) and
        (T, 2, 21, 3) inputs using canonical preprocess_sequence().
        """
        if not self.is_model_available or self._model is None or self._compiled_infer is None:
            return PredictionResult(
                is_model_ready=False,
                predicted_label=None,
                confidence=0.0,
                probabilities={},
                status_message=self.load_error or UNTRAINED_STATUS_MESSAGE,
            )

        if sequence is None:
            return PredictionResult(
                is_model_ready=True,
                predicted_label=None,
                confidence=0.0,
                probabilities={},
                status_message="Collecting temporal frames...",
            )

        arr = np.asarray(sequence, dtype=np.float32)

        if arr.ndim == 3 and arr.shape == (1, self.expected_seq_len, self.expected_features):
            seq = arr
        elif arr.ndim == 4 and arr.shape[1:] == (2, NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
            processed = preprocess_sequence(
                arr,
                expected_length=self.expected_seq_len,
                feature_mode=self.feature_mode,
            )
            seq = np.expand_dims(processed, axis=0)
        elif arr.ndim == 3 and arr.shape[1:] == (NUM_HAND_LANDMARKS, COORDS_PER_LANDMARK):
            processed = preprocess_sequence(
                arr,
                expected_length=self.expected_seq_len,
                feature_mode=self.feature_mode,
            )
            seq = np.expand_dims(processed, axis=0)
        elif arr.ndim == 2 and arr.shape[1] in (
            NUM_FEATURES,
            TWO_HAND_FEATURES,
            TWO_HAND_REL_FEATURES,
            MULTIMODAL_FEATURES,
        ):
            already_norm = True if is_already_normalized is None else is_already_normalized
            processed = preprocess_sequence(
                arr,
                expected_length=self.expected_seq_len,
                feature_mode=self.feature_mode,
                is_already_normalized=already_norm,
            )
            seq = np.expand_dims(processed, axis=0)
        else:
            return PredictionResult(
                is_model_ready=True,
                predicted_label=None,
                confidence=0.0,
                probabilities={},
                status_message=(
                    f"Unsupported sequence shape {arr.shape}; expected "
                    f"(1, {self.expected_seq_len}, {self.expected_features})."
                ),
            )

        with self._lock:
            if self._compiled_infer is None:
                return PredictionResult(
                    is_model_ready=False,
                    predicted_label=None,
                    confidence=0.0,
                    probabilities={},
                    status_message=self.load_error or UNTRAINED_STATUS_MESSAGE,
                )
            logits = self._compiled_infer(seq).numpy()[0]
        probs = {
            label: float(logits[idx]) for idx, label in enumerate(self.class_names)
        }
        best_idx = int(np.argmax(logits))
        best_label = self.class_names[best_idx]
        best_conf = float(logits[best_idx])
        sorted_vals = np.sort(logits)
        top2_conf = float(sorted_vals[-2]) if len(sorted_vals) >= 2 else 0.0

        return PredictionResult(
            is_model_ready=True,
            predicted_label=best_label,
            confidence=best_conf,
            top2_confidence=top2_conf,
            margin=max(0.0, best_conf - top2_conf),
            probabilities=probs,
            status_message="Prediction ready",
        )

    def predict_static_frame(self, normalized_frame_vec: Optional[np.ndarray]) -> PredictionResult:
        """Run compiled single-frame inference on the optional Static ISL Classifier Branch."""
        if not self.is_static_branch_available or self._static_compiled_infer is None or normalized_frame_vec is None:
            return PredictionResult(is_model_ready=False, predicted_label=None, confidence=0.0, probabilities={})

        vec = np.asarray(normalized_frame_vec, dtype=np.float32).reshape(1, -1)
        if vec.shape[1] != self.static_expected_features:
            if vec.shape[1] > self.static_expected_features:
                vec = vec[:, : self.static_expected_features]
            else:
                return PredictionResult(is_model_ready=True, predicted_label=None, confidence=0.0, probabilities={})

        with self._lock:
            logits = self._static_compiled_infer(vec).numpy()[0]

        probs = {lbl: float(logits[idx]) for idx, lbl in enumerate(self.static_class_names)}
        best_idx = int(np.argmax(logits))
        best_conf = float(logits[best_idx])
        sorted_vals = np.sort(logits)
        top2_conf = float(sorted_vals[-2]) if len(sorted_vals) >= 2 else 0.0
        return PredictionResult(
            is_model_ready=True,
            predicted_label=self.static_class_names[best_idx],
            confidence=best_conf,
            top2_confidence=top2_conf,
            margin=max(0.0, best_conf - top2_conf),
            probabilities=probs,
            status_message="Static prediction ready",
        )
