"""
Dedicated background video-processing thread for Signa live recognition.

Decouples webcam capture, MediaPipe 21-landmark detection, incremental sequence
caching, frame-skipped GRU inference, and rolling-window prediction smoothing
from Streamlit UI rendering to prevent blocking reruns and maintain high FPS.
"""

import base64
from dataclasses import dataclass, field
import gc
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.camera import WebcamManager
from backend.config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_FEATURE_MODE,
    DEFAULT_INFERENCE_STRIDE,
    DEFAULT_LANDMARK_STRIDE,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_REQUIRE_RELEASE_BEFORE_REPEAT,
    DEFAULT_SMOOTHING_WINDOW,
    DEFAULT_STABILITY_FRAMES,
    FRAME_WIDTH,
    REJECT_CLASS_LABEL,
    SEQUENCE_LENGTH,
    is_reject_label,
)
from backend.collect_data import create_session_id, save_gesture_sample
from backend.continuous_recognition import compute_frame_motion_energy
from backend.hand_detection import HandDetectionResult, HandDetector
from backend.multimodal_features import MultimodalExtractor
from backend.preprocessing import SequenceBuffer
from backend.recognition import PredictionSmoother, SignRecognizer, UNTRAINED_STATUS_MESSAGE
from backend.text_output import RecognitionEvent, TextOutputManager


def _encode_rgb_to_jpeg(
    rgb_frame: Optional[np.ndarray],
    quality: int = 66,
    max_width: int = 520,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Encode an RGB frame to compact JPEG bytes and an inline data URI for fast browser streaming."""
    if rgb_frame is None:
        return None, None
    h, w = rgb_frame.shape[:2]
    src = rgb_frame
    if max_width > 0 and w > max_width:
        new_h = max(1, int(round(h * (max_width / float(w)))))
        src = cv2.resize(rgb_frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(src, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return None, None
    raw = buf.tobytes()
    data_uri = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
    return raw, data_uri


@dataclass
class ProcessorSnapshot:
    """Thread-safe immutable snapshot read by the Streamlit UI fragment."""

    running: bool = False
    frame_id: int = 0
    annotated_frame_rgb: Optional[np.ndarray] = None
    annotated_frame_jpeg: Optional[bytes] = None
    annotated_frame_data_uri: Optional[str] = None
    hand_detected: bool = False
    hands_count: int = 0
    handedness: str = "None"
    sample_landmarks: Optional[np.ndarray] = None  # Primary hand (21, 3)
    sample_norm_vec: Optional[np.ndarray] = None
    buffer_length: int = 0
    buffer_valid_count: int = 0
    sequence_length: int = SEQUENCE_LENGTH
    model_ready: bool = False
    feature_mode: str = DEFAULT_FEATURE_MODE
    predicted_label: Optional[str] = None
    confidence: float = 0.0
    margin: float = 0.0
    probabilities: Dict[str, float] = field(default_factory=dict)
    stability_state: str = "Idle"
    feedback_message: str = "Click Start Camera to begin."
    latest_accepted_sign: Optional[str] = None
    accumulated_text: str = ""
    history: List[RecognitionEvent] = field(default_factory=list)
    text_revision: int = 0
    capture_fps: float = 0.0
    avg_mediapipe_ms: float = 0.0
    avg_inference_ms: float = 0.0
    last_error: str = ""
    detected_hands_payload: List[Dict[str, Any]] = field(default_factory=list)


class RealtimeVideoProcessor:
    """
    Runs OpenCV capture + MediaPipe + frame-skipped GRU recognition on a
    dedicated daemon thread (or accepts incoming browser WebRTC frames) and
    exposes thread-safe state snapshots to the UI.
    """

    def __init__(
        self,
        webcam: Optional[WebcamManager],
        detector: HandDetector,
        recognizer: SignRecognizer,
    ) -> None:
        self.webcam = webcam
        self.detector = detector
        self.recognizer = recognizer

        self.sequence_buffer = SequenceBuffer(sequence_length=SEQUENCE_LENGTH)
        self.smoother = PredictionSmoother(window_size=DEFAULT_SMOOTHING_WINDOW)
        self.static_smoother = PredictionSmoother(window_size=min(3, max(2, DEFAULT_SMOOTHING_WINDOW)))
        self.text_manager = TextOutputManager(
            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
            stability_frames=DEFAULT_STABILITY_FRAMES,
            cooldown_seconds=DEFAULT_COOLDOWN_SECONDS,
            require_release_before_repeat=DEFAULT_REQUIRE_RELEASE_BEFORE_REPEAT,
            margin_threshold=DEFAULT_MARGIN_THRESHOLD,
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.owner_session_id: Optional[str] = None

        # Runtime configurable parameters
        self.camera_index: int = DEFAULT_CAMERA_INDEX
        self.mirror_feed: bool = True
        self.landmark_stride: int = DEFAULT_LANDMARK_STRIDE
        self.inference_stride: int = DEFAULT_INFERENCE_STRIDE
        self.max_hands: int = 2
        self.public_overlay: bool = False
        self.min_ready_frames: Optional[int] = None
        self.ui_heartbeat_timeout: float = 5.0
        self._last_ui_poll_time: float = time.monotonic()
        self._mm_extractor: Optional[MultimodalExtractor] = None

        self._reset_runtime_pipeline_state()
        self._snapshot = ProcessorSnapshot(model_ready=recognizer.is_model_available)

    def _reset_runtime_pipeline_state(self) -> None:
        """Reset per-stream counters, EMA timings, and prediction trackers."""
        self._frame_counter = 0
        self._valid_step_counter = 0
        self._last_det: Optional[HandDetectionResult] = None
        self._last_pred_label: Optional[str] = None
        self._last_pred_conf: float = 0.0
        self._last_pred_margin: float = 0.0
        self._last_probs: Dict[str, float] = {}
        self._fps_t0 = time.perf_counter()
        self._fps_frames = 0
        self._capture_fps = 0.0
        self._ema_mp_ms = 0.0
        self._ema_inf_ms = 0.0
        self._prev_norm_136: Optional[np.ndarray] = None
        self._static_hold_streak = 0
        self._external_synced = False
        self._external_active = False

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def is_owned_by(self, session_id: Optional[str]) -> bool:
        with self._lock:
            return bool(session_id and self.owner_session_id == session_id)

    def configure(
        self,
        mirror_feed: bool,
        landmark_stride: int,
        inference_stride: int,
        confidence_threshold: float,
        smoothing_window: int,
        stability_frames: int,
        cooldown_seconds: float,
        require_release: bool,
        max_hands: int = 2,
        public_overlay: Optional[bool] = None,
        margin_threshold: Optional[float] = None,
        min_ready_frames: Optional[int] = None,
    ) -> None:
        """Update performance and prediction stability parameters without restarting camera."""
        with self._lock:
            self.mirror_feed = bool(mirror_feed)
            self.landmark_stride = max(1, int(landmark_stride))
            self.inference_stride = max(1, int(inference_stride))
            self.max_hands = max(1, min(2, int(max_hands)))
            if public_overlay is not None:
                self.public_overlay = bool(public_overlay)
            self.min_ready_frames = min_ready_frames
            self.smoother.configure(smoothing_window)
            self.static_smoother.configure(min(3, max(2, smoothing_window)))
            self.text_manager.configure(
                confidence_threshold=confidence_threshold,
                stability_frames=stability_frames,
                cooldown_seconds=cooldown_seconds,
                require_release_before_repeat=require_release,
                margin_threshold=margin_threshold,
            )

    def start(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        owner_session_id: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Start dedicated background video processing thread (hot-reloading any promoted model)."""
        self.stop()
        if self.webcam is None:
            return False, "No local camera device manager attached."
        self.recognizer.sync_with_disk()

        self.camera_index = int(camera_index)
        ok, msg = self.webcam.open(self.camera_index)
        if not ok:
            with self._lock:
                self.owner_session_id = None
                self._snapshot = ProcessorSnapshot(
                    running=False,
                    model_ready=self.recognizer.is_model_available,
                    accumulated_text=self.text_manager.get_accumulated_text(),
                    latest_accepted_sign=self.text_manager.latest_accepted_sign,
                    history=list(self.text_manager.history),
                    text_revision=self.text_manager.text_revision,
                    last_error=msg,
                )
            return False, msg

        # Configure detector & sequence buffer for loaded model (or 2-hand preview if untrained)
        target_hands = (
            2
            if (
                not self.recognizer.is_model_available
                or self.recognizer.feature_mode in ("two_hands", "two_hands_rel", "multimodal")
                or self.max_hands == 2
            )
            else 1
        )
        self.detector.set_max_num_hands(target_hands)
        active_mode = (
            self.recognizer.feature_mode
            if self.recognizer.is_model_available
            else "two_hands"
        )
        if active_mode == "multimodal" and self._mm_extractor is None:
            self._mm_extractor = MultimodalExtractor(enable_pose=True, enable_face=True, auto_download=True)
        self.sequence_buffer.set_feature_mode(active_mode)
        self.sequence_buffer.reset()
        self.smoother.reset()
        self.static_smoother.reset()
        self.text_manager.reset_candidate()

        self._stop_event.clear()
        with self._lock:
            self.owner_session_id = owner_session_id
            self._last_ui_poll_time = time.monotonic()
            self._snapshot = ProcessorSnapshot(
                running=True,
                model_ready=self.recognizer.is_model_available,
                feature_mode=active_mode,
                sequence_length=SEQUENCE_LENGTH,
                stability_state=self.text_manager.stability_state,
                feedback_message="Starting webcam preview...",
                latest_accepted_sign=self.text_manager.latest_accepted_sign,
                accumulated_text=self.text_manager.get_accumulated_text(),
                history=list(self.text_manager.history),
                text_revision=self.text_manager.text_revision,
                last_error="",
            )

        self._thread = threading.Thread(
            target=self._run_loop,
            name="signa-video-processor",
            daemon=True,
        )
        self._thread.start()
        return True, msg

    def stop(self) -> None:
        """Stop background thread and release webcam cleanly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        if self.webcam is not None:
            self.webcam.release()
        self.sequence_buffer.reset()
        self.smoother.reset()
        self.static_smoother.reset()
        self.text_manager.reset_candidate()
        self._reset_runtime_pipeline_state()
        with self._lock:
            self.owner_session_id = None
            self._snapshot.running = False
            self._snapshot.annotated_frame_rgb = None
            self._snapshot.annotated_frame_jpeg = None
            self._snapshot.annotated_frame_data_uri = None
            self._snapshot.hand_detected = False
            self._snapshot.hands_count = 0
            self._snapshot.buffer_length = 0
            self._snapshot.buffer_valid_count = 0
        gc.collect()

    def clear_text_only(self) -> None:
        """Clear accumulated text output while keeping recognition history."""
        with self._lock:
            self.text_manager.clear_text_only()
            self._snapshot.accumulated_text = ""
            self._snapshot.latest_accepted_sign = None
            self._snapshot.text_revision = self.text_manager.text_revision
            self._snapshot.stability_state = self.text_manager.stability_state
            self._snapshot.feedback_message = self.text_manager.feedback_message

    def clear_history(self) -> None:
        """Clear recognition history entries while keeping accumulated text."""
        with self._lock:
            self.text_manager.clear_history()
            self._snapshot.history = []
            self._snapshot.text_revision = self.text_manager.text_revision

    def set_timezone_offset(self, tz_offset_minutes: Optional[int]) -> None:
        """Set visitor browser timezone offset thread-safely for event timestamps."""
        with self._lock:
            self.text_manager.set_timezone_offset(tz_offset_minutes)

    def clear_text(self) -> None:
        with self._lock:
            self.text_manager.clear()
            self._snapshot.accumulated_text = ""
            self._snapshot.latest_accepted_sign = None
            self._snapshot.history = []
            self._snapshot.text_revision = self.text_manager.text_revision
            self._snapshot.stability_state = self.text_manager.stability_state
            self._snapshot.feedback_message = self.text_manager.feedback_message

    def add_space(self) -> None:
        with self._lock:
            self.text_manager.add_space()
            self._snapshot.accumulated_text = self.text_manager.get_accumulated_text()
            self._snapshot.text_revision = self.text_manager.text_revision

    def backspace(self) -> None:
        with self._lock:
            self.text_manager.backspace()
            self._snapshot.accumulated_text = self.text_manager.get_accumulated_text()
            self._snapshot.text_revision = self.text_manager.text_revision

    def get_snapshot(self, update_heartbeat: bool = True) -> ProcessorSnapshot:
        """Return latest state snapshot safely for Streamlit UI rendering."""
        with self._lock:
            if update_heartbeat:
                self._last_ui_poll_time = time.monotonic()
            return ProcessorSnapshot(
                running=self._snapshot.running,
                frame_id=self._snapshot.frame_id,
                annotated_frame_rgb=self._snapshot.annotated_frame_rgb,
                annotated_frame_jpeg=self._snapshot.annotated_frame_jpeg,
                annotated_frame_data_uri=self._snapshot.annotated_frame_data_uri,
                hand_detected=self._snapshot.hand_detected,
                hands_count=self._snapshot.hands_count,
                handedness=self._snapshot.handedness,
                sample_landmarks=self._snapshot.sample_landmarks,
                sample_norm_vec=self._snapshot.sample_norm_vec,
                buffer_length=self._snapshot.buffer_length,
                buffer_valid_count=self._snapshot.buffer_valid_count,
                sequence_length=self._snapshot.sequence_length,
                model_ready=self._snapshot.model_ready,
                feature_mode=self._snapshot.feature_mode,
                predicted_label=self._snapshot.predicted_label,
                confidence=self._snapshot.confidence,
                margin=self._snapshot.margin,
                probabilities=dict(self._snapshot.probabilities),
                stability_state=self._snapshot.stability_state,
                feedback_message=self._snapshot.feedback_message,
                latest_accepted_sign=self._snapshot.latest_accepted_sign,
                accumulated_text=self._snapshot.accumulated_text,
                history=list(self._snapshot.history),
                text_revision=self._snapshot.text_revision,
                capture_fps=self._snapshot.capture_fps,
                avg_mediapipe_ms=self._snapshot.avg_mediapipe_ms,
                avg_inference_ms=self._snapshot.avg_inference_ms,
                last_error=self._snapshot.last_error,
                detected_hands_payload=list(self._snapshot.detected_hands_payload),
            )

    def reset_external_session(self) -> None:
        """Prepare processor state for an incoming browser WebRTC video stream."""
        self.recognizer.sync_with_disk()
        target_hands = (
            2
            if (
                not self.recognizer.is_model_available
                or self.recognizer.feature_mode in ("two_hands", "two_hands_rel", "multimodal")
                or self.max_hands == 2
            )
            else 1
        )
        self.detector.set_max_num_hands(target_hands)
        active_mode = (
            self.recognizer.feature_mode
            if self.recognizer.is_model_available
            else "two_hands"
        )
        if active_mode == "multimodal" and self._mm_extractor is None:
            self._mm_extractor = MultimodalExtractor(enable_pose=True, enable_face=True, auto_download=True)
        self.sequence_buffer.set_feature_mode(active_mode)
        self.sequence_buffer.reset()
        self.smoother.reset()
        self.static_smoother.reset()
        self.text_manager.reset_candidate()
        self._reset_runtime_pipeline_state()
        self._external_synced = True
        self._external_active = True
        with self._lock:
            self._last_ui_poll_time = time.monotonic()
            self._snapshot = ProcessorSnapshot(
                running=True,
                model_ready=self.recognizer.is_model_available,
                feature_mode=active_mode,
                sequence_length=SEQUENCE_LENGTH,
                stability_state=self.text_manager.stability_state,
                feedback_message="Starting browser camera...",
                latest_accepted_sign=self.text_manager.latest_accepted_sign,
                accumulated_text=self.text_manager.get_accumulated_text(),
                history=list(self.text_manager.history),
                text_revision=self.text_manager.text_revision,
                last_error="",
            )

    def stop_external_session(self) -> None:
        """Cleanly reset transient buffers when browser WebRTC stream stops, preserving text history."""
        self.sequence_buffer.reset()
        self.smoother.reset()
        self.static_smoother.reset()
        self.text_manager.reset_candidate()
        self._reset_runtime_pipeline_state()
        with self._lock:
            self._snapshot.running = False
            self._snapshot.annotated_frame_rgb = None
            self._snapshot.annotated_frame_jpeg = None
            self._snapshot.annotated_frame_data_uri = None
            self._snapshot.hand_detected = False
            self._snapshot.hands_count = 0
            self._snapshot.buffer_length = 0
            self._snapshot.buffer_valid_count = 0
            self._snapshot.predicted_label = None
            self._snapshot.confidence = 0.0
            self._snapshot.margin = 0.0

    def process_external_bgr_frame(
        self,
        bgr_frame: np.ndarray,
        *,
        render_annotated: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Process a single unmirrored BGR video frame arriving from a browser stream
        and optionally return the RGB annotated preview frame.
        """
        if not self._external_synced:
            self.reset_external_session()
        if bgr_frame.shape[1] > FRAME_WIDTH:
            new_h = max(1, int(round(bgr_frame.shape[0] * (FRAME_WIDTH / float(bgr_frame.shape[1])))))
            bgr_frame = cv2.resize(bgr_frame, (FRAME_WIDTH, new_h), interpolation=cv2.INTER_AREA)
        return self._process_bgr_frame(
            bgr_frame,
            encode_jpeg=False,
            render_annotated=render_annotated,
            external_active=True,
        )

    def process_jpeg_base64_frame(self, data_url_or_b64: str) -> ProcessorSnapshot:
        """Decode a browser-captured JPEG base64 frame and update recognition state."""
        raw_b64 = data_url_or_b64.split(",", 1)[1] if "," in data_url_or_b64 else data_url_or_b64
        jpg_bytes = base64.b64decode(raw_b64)
        np_buf = np.frombuffer(jpg_bytes, dtype=np.uint8)
        bgr_frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if bgr_frame is not None and bgr_frame.size > 0:
            self.process_external_bgr_frame(bgr_frame, render_annotated=False)
        return self.get_snapshot(update_heartbeat=True)

    def _eval_smoothed_static(
        self,
        vec_136: np.ndarray,
    ) -> Tuple[Optional[str], float, float, Dict[str, float]]:
        st_pred = self.recognizer.predict_static_frame(vec_136)
        if st_pred.predicted_label and st_pred.probabilities:
            sl, sc, sp = self.static_smoother.update(
                st_pred.probabilities,
                self.recognizer.static_class_names,
            )
            s_sorted = sorted(sp.values(), reverse=True)
            s_mar = float(s_sorted[0] - s_sorted[1]) if len(s_sorted) >= 2 else float(sc)
            return sl, sc, s_mar, sp
        return None, 0.0, 0.0, {}

    def _process_bgr_frame(
        self,
        bgr_frame: np.ndarray,
        *,
        encode_jpeg: bool = True,
        render_annotated: bool = True,
        external_active: bool = False,
    ) -> Optional[np.ndarray]:
        """Shared single-frame recognition pipeline used by OpenCV thread and browser streams."""
        self._frame_counter += 1
        self._fps_frames += 1

        use_public = self.public_overlay
        ran_mediapipe = self._last_det is None or (self._frame_counter % self.landmark_stride == 0)
        if ran_mediapipe:
            t_mp0 = time.perf_counter()
            det_res = self.detector.process_frame(bgr_frame, draw=False, public_overlay=False)
            mp_ms = (time.perf_counter() - t_mp0) * 1000.0
            self._ema_mp_ms = mp_ms if self._ema_mp_ms == 0.0 else (0.85 * self._ema_mp_ms + 0.15 * mp_ms)
            self._last_det = det_res
        else:
            det_res = self._last_det

        annotated_rgb: Optional[np.ndarray] = None
        if render_annotated or encode_jpeg:
            annotated_rgb = HandDetector.render_annotated_rgb(
                bgr_frame,
                det_res,
                mirror_display=self.mirror_feed,
                public_overlay=use_public,
            )

        with self._lock:
            self._external_active = external_active
            model_ready = self.recognizer.is_model_available
            active_mode = self.recognizer.feature_mode if model_ready else "two_hands"
            self.sequence_buffer.set_feature_mode(active_mode)

            pose_vec = None
            face_vec = None
            if active_mode == "multimodal" and self._mm_extractor is not None and det_res.hand_detected:
                rgb_mm = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                pose_vec, face_vec = self._mm_extractor.extract_aux_vectors(rgb_mm)

            hand_detected, norm_vec = self.sequence_buffer.update(
                det_res.landmarks,
                det_res.two_hand_landmarks,
                pose_vec=pose_vec,
                face_vec=face_vec,
            )

            if not hand_detected:
                self.smoother.reset()
                self.static_smoother.reset()
                self.text_manager.reset_candidate()
                self._last_pred_label = None
                self._last_pred_conf = 0.0
                self._last_pred_margin = 0.0
                self._last_probs = {}
                self._valid_step_counter = 0
                self._prev_norm_136 = None
                self._static_hold_streak = 0
            elif not model_ready:
                self._last_pred_label = None
                self._last_pred_conf = 0.0
                self._last_pred_margin = 0.0
                self._last_probs = {}
                self.text_manager.stability_state = "Untrained"
                self.text_manager.feedback_message = UNTRAINED_STATUS_MESSAGE
            else:
                cur_vec_136 = self.sequence_buffer._norm_frames_2h_rel[-1] if self.sequence_buffer._norm_frames_2h_rel else None
                m_energy = 1.0
                low_fps_browser = self.min_ready_frames is not None
                hold_motion_thresh = 0.042 if low_fps_browser else 0.020
                override_motion_thresh = 0.028 if low_fps_browser else 0.012
                static_streak_needed = 2 if low_fps_browser else 3
                if ran_mediapipe:
                    m_energy = compute_frame_motion_energy(self._prev_norm_136, cur_vec_136)
                    self._prev_norm_136 = cur_vec_136
                    if m_energy < hold_motion_thresh:
                        self._static_hold_streak += 1
                    else:
                        self._static_hold_streak = 0
                        self.static_smoother.reset()

                seq_tensor = self.sequence_buffer.get_sequence(
                    feature_mode=active_mode,
                    min_ready_frames=self.min_ready_frames,
                )
                if seq_tensor is not None:
                    self._valid_step_counter += 1
                    if self._valid_step_counter == 1 or (self._valid_step_counter % self.inference_stride == 0):
                        t_inf0 = time.perf_counter()
                        pred = self.recognizer.predict_sequence(seq_tensor)
                        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                        self._ema_inf_ms = inf_ms if self._ema_inf_ms == 0.0 else (0.85 * self._ema_inf_ms + 0.15 * inf_ms)

                        if pred.predicted_label is not None and pred.probabilities:
                            sm_label, sm_conf, sm_probs = self.smoother.update(
                                pred.probabilities,
                                self.recognizer.class_names,
                            )
                            sorted_p = sorted(sm_probs.values(), reverse=True)
                            sm_margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) >= 2 else float(sm_conf)

                            dyn_valid = (
                                sm_label is not None
                                and not is_reject_label(sm_label)
                                and sm_conf >= self.text_manager.confidence_threshold
                                and sm_margin >= self.text_manager.margin_threshold
                            )
                            if (
                                self.recognizer.is_static_branch_available
                                and self._static_hold_streak >= static_streak_needed
                                and cur_vec_136 is not None
                            ):
                                st_lbl, st_conf, st_mar, st_probs = self._eval_smoothed_static(cur_vec_136)
                                st_valid = (
                                    st_lbl is not None
                                    and not is_reject_label(st_lbl)
                                    and st_conf >= max(0.80, self.text_manager.confidence_threshold)
                                    and st_mar >= max(0.25, self.text_manager.margin_threshold)
                                )
                                if st_valid and (
                                    not dyn_valid
                                    or (
                                        self._static_hold_streak >= (static_streak_needed + 1)
                                        and m_energy < override_motion_thresh
                                        and st_conf >= 0.90
                                        and st_mar >= 0.45
                                        and sm_label not in ("HELLO", "YES", "NO", "THANK_YOU")
                                    )
                                ):
                                    sm_label = st_lbl
                                    sm_conf = st_conf
                                    sm_margin = st_mar
                                    sm_probs = st_probs

                            if sm_label is None or is_reject_label(sm_label) or sm_conf < 0.55:
                                self._last_pred_label = None
                                self._last_pred_conf = 0.0
                                self._last_pred_margin = 0.0
                                self._last_probs = sm_probs
                                self.text_manager.update(REJECT_CLASS_LABEL, sm_conf, margin=sm_margin)
                            else:
                                self._last_pred_label = sm_label
                                self._last_pred_conf = sm_conf
                                self._last_pred_margin = sm_margin
                                self._last_probs = sm_probs
                                self.text_manager.update(sm_label, sm_conf, margin=sm_margin)
                elif (
                    self.recognizer.is_static_branch_available
                    and self._static_hold_streak >= static_streak_needed
                    and cur_vec_136 is not None
                ):
                    self._valid_step_counter += 1
                    if self._valid_step_counter == 1 or (self._valid_step_counter % self.inference_stride == 0):
                        st_lbl, st_conf, st_mar, st_probs = self._eval_smoothed_static(cur_vec_136)
                        if (
                            st_lbl is not None
                            and not is_reject_label(st_lbl)
                            and st_conf >= max(0.80, self.text_manager.confidence_threshold)
                            and st_mar >= max(0.25, self.text_manager.margin_threshold)
                        ):
                            self._last_pred_label = st_lbl
                            self._last_pred_conf = st_conf
                            self._last_pred_margin = st_mar
                            self._last_probs = st_probs
                            self.text_manager.update(st_lbl, st_conf, margin=st_mar)
                        else:
                            self._last_pred_label = None
                            self._last_pred_conf = 0.0
                            self._last_pred_margin = 0.0
                            self._last_probs = {}
                            self.text_manager.update(REJECT_CLASS_LABEL, st_conf, margin=st_mar)
                else:
                    self._last_pred_label = None
                    self._last_pred_conf = 0.0
                    self._last_pred_margin = 0.0
                    self._last_probs = {}
                    self.text_manager.stability_state = "Buffering"
                    self.text_manager.feedback_message = (
                        f"Buffering sequence ({self.sequence_buffer.current_length}/{SEQUENCE_LENGTH} frames)..."
                    )

            now_t = time.perf_counter()
            if self._frame_counter == 1:
                self._fps_t0 = now_t
                self._fps_frames = 0
            elif now_t - self._fps_t0 >= 0.5:
                self._capture_fps = self._fps_frames / (now_t - self._fps_t0)
                self._fps_t0 = now_t
                self._fps_frames = 0

            if encode_jpeg:
                frame_jpeg, frame_data_uri = _encode_rgb_to_jpeg(annotated_rgb)
            else:
                frame_jpeg, frame_data_uri = None, None

            hands_payload: List[Dict[str, Any]] = []
            if det_res is not None and det_res.hand_detected:
                src_hands = det_res.detected_hands or ([det_res.landmarks] if det_res.landmarks is not None else [])
                src_labels = list(det_res.handedness_list) if det_res.handedness_list else [det_res.handedness] * len(src_hands)
                for h_idx, h_arr in enumerate(src_hands[:2]):
                    lbl = "Hand" if use_public else (src_labels[h_idx] if h_idx < len(src_labels) else "Hand")
                    pts = [[round(float(pt[0]), 4), round(float(pt[1]), 4)] for pt in h_arr[:21]]
                    hands_payload.append({"label": lbl, "points": pts})

            self._snapshot = ProcessorSnapshot(
                running=True,
                frame_id=self._frame_counter,
                annotated_frame_rgb=annotated_rgb if encode_jpeg else None,
                annotated_frame_jpeg=frame_jpeg,
                annotated_frame_data_uri=frame_data_uri,
                hand_detected=hand_detected,
                hands_count=det_res.hands_count,
                handedness=det_res.handedness,
                sample_landmarks=det_res.landmarks,
                sample_norm_vec=norm_vec if hand_detected else None,
                buffer_length=self.sequence_buffer.current_length,
                buffer_valid_count=self.sequence_buffer.valid_frame_count,
                sequence_length=SEQUENCE_LENGTH,
                model_ready=model_ready,
                feature_mode=active_mode,
                predicted_label=self._last_pred_label,
                confidence=self._last_pred_conf,
                margin=self._last_pred_margin,
                probabilities=self._last_probs,
                stability_state=self.text_manager.stability_state,
                feedback_message=self.text_manager.feedback_message,
                latest_accepted_sign=self.text_manager.latest_accepted_sign,
                accumulated_text=self.text_manager.get_accumulated_text(),
                history=list(self.text_manager.history),
                text_revision=self.text_manager.text_revision,
                capture_fps=self._capture_fps,
                avg_mediapipe_ms=self._ema_mp_ms,
                avg_inference_ms=self._ema_inf_ms,
                last_error=det_res.error_message if det_res and det_res.error_message else "",
                detected_hands_payload=hands_payload,
            )
        return annotated_rgb

    def _run_loop(self) -> None:
        """Main background capture + landmark + frame-skipped GRU loop."""
        self._reset_runtime_pipeline_state()

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    idle_elapsed = time.monotonic() - self._last_ui_poll_time
                if idle_elapsed > self.ui_heartbeat_timeout:
                    with self._lock:
                        self._snapshot.running = False
                        self._snapshot.last_error = ""
                    break

                # Always capture unmirrored anatomical frame for MediaPipe so Right/Left
                # handedness & coordinates match INCLUDE-50 / RealSign62 exactly;
                # flip ONLY the rendered selfie preview cleanly afterwards.
                ok, bgr_frame, err_msg = self.webcam.read_frame(mirror=False)
                if not ok or bgr_frame is None:
                    with self._lock:
                        self._snapshot.running = False
                        self._snapshot.last_error = err_msg or "Webcam stream disconnected."
                    break

                self._process_bgr_frame(bgr_frame, encode_jpeg=True, external_active=False)
                time.sleep(0.005)
        finally:
            if self.webcam is not None:
                self.webcam.release()
            with self._lock:
                self.owner_session_id = None
                self._snapshot.running = False
                self._snapshot.annotated_frame_rgb = None
                self._snapshot.annotated_frame_jpeg = None
                self._snapshot.annotated_frame_data_uri = None


@dataclass
class CollectorSnapshot:
    """Thread-safe snapshot for background dataset sequence recording."""

    running: bool = False
    frame_id: int = 0
    annotated_frame_rgb: Optional[np.ndarray] = None
    annotated_frame_jpeg: Optional[bytes] = None
    annotated_frame_data_uri: Optional[str] = None
    hand_detected: bool = False
    hands_count: int = 0
    handedness: str = "None"
    burst_remaining: int = 0
    target_label: str = ""
    frames_captured: int = 0
    sequence_length: int = SEQUENCE_LENGTH
    feedback: str = ""
    last_error: str = ""
    saved_revision: int = 0


class CollectorCameraRunner:
    """
    Dedicated background thread for webcam preview and 30-frame sequence recording
    on the Dataset Collection page without blocking Streamlit UI interactions.
    """

    def __init__(self, webcam: WebcamManager, detector: HandDetector) -> None:
        self.webcam = webcam
        self.detector = detector
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.owner_session_id: Optional[str] = None

        self.mirror_feed: bool = True
        self.hand_mode_count: int = 1
        self._session_id: str = create_session_id()
        self._signer: str = "default"
        self._lighting: str = "normal"
        self._background: str = "standard"
        self._signing_speed: str = "normal"
        self._camera_distance: str = "medium"
        self._handedness: str = "right"
        self._sign_type: str = "dynamic"
        self._capture_multimodal: bool = False
        self._sequence_length: int = SEQUENCE_LENGTH
        self._mm_extractor: Optional[MultimodalExtractor] = None
        self.ui_heartbeat_timeout: float = 5.0
        self._last_ui_poll_time: float = time.monotonic()

        self._snapshot = CollectorSnapshot()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def is_owned_by(self, session_id: Optional[str]) -> bool:
        with self._lock:
            return bool(session_id and self.owner_session_id == session_id)

    def start(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        hands: int = 1,
        owner_session_id: Optional[str] = None,
    ) -> tuple[bool, str]:
        self.stop()
        self.hand_mode_count = 2 if int(hands) >= 2 else 1
        ok, msg = self.webcam.open(camera_index)
        if not ok:
            with self._lock:
                self.owner_session_id = None
                self._snapshot = CollectorSnapshot(running=False, last_error=msg)
            return False, msg

        self.detector.set_max_num_hands(self.hand_mode_count)
        self._session_id = create_session_id()
        self._stop_event.clear()
        with self._lock:
            self.owner_session_id = owner_session_id
            self._last_ui_poll_time = time.monotonic()
            self._snapshot = CollectorSnapshot(running=True)

        self._thread = threading.Thread(
            target=self._run_loop,
            name="signa-dataset-collector",
            daemon=True,
        )
        self._thread.start()
        return True, msg

    def set_hand_mode(self, hands: int) -> None:
        target = 2 if int(hands) >= 2 else 1
        if target != self.hand_mode_count:
            self.hand_mode_count = target
            self.detector.set_max_num_hands(target)

    def trigger_recording(
        self,
        label: str,
        count: int,
        hands: int = 1,
        signer: str = "default",
        lighting: str = "normal",
        background: str = "standard",
        signing_speed: str = "normal",
        camera_distance: str = "medium",
        handedness: str = "right",
        sign_type: str = "dynamic",
        capture_multimodal: bool = False,
        sequence_length: int = SEQUENCE_LENGTH,
    ) -> None:
        clean = (label or "").strip()
        if not clean:
            with self._lock:
                self._snapshot.last_error = "Enter or select a gesture label before recording."
            return
        self.set_hand_mode(hands)
        if capture_multimodal and self._mm_extractor is None:
            self._mm_extractor = MultimodalExtractor(enable_pose=True, enable_face=True, auto_download=True)
        with self._lock:
            self._signer = signer or "default"
            self._lighting = lighting or "normal"
            self._background = background or "standard"
            self._signing_speed = signing_speed or "normal"
            self._camera_distance = camera_distance or "medium"
            self._handedness = handedness or "right"
            self._sign_type = sign_type or "dynamic"
            self._capture_multimodal = bool(capture_multimodal)
            self._sequence_length = max(8, int(sequence_length))
            self._snapshot.target_label = clean
            self._snapshot.burst_remaining = max(1, int(count))
            self._snapshot.sequence_length = self._sequence_length
            self._snapshot.frames_captured = 0
            self._snapshot.last_error = ""
            self._snapshot.feedback = ""

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        self.webcam.release()
        with self._lock:
            self.owner_session_id = None
            self._snapshot.running = False
            self._snapshot.annotated_frame_rgb = None
            self._snapshot.annotated_frame_jpeg = None
            self._snapshot.annotated_frame_data_uri = None
            self._snapshot.burst_remaining = 0
            self._snapshot.frames_captured = 0
        gc.collect()

    def get_snapshot(self, update_heartbeat: bool = True) -> CollectorSnapshot:
        with self._lock:
            if update_heartbeat:
                self._last_ui_poll_time = time.monotonic()
            return CollectorSnapshot(
                running=self._snapshot.running,
                frame_id=self._snapshot.frame_id,
                annotated_frame_rgb=self._snapshot.annotated_frame_rgb,
                annotated_frame_jpeg=self._snapshot.annotated_frame_jpeg,
                annotated_frame_data_uri=self._snapshot.annotated_frame_data_uri,
                hand_detected=self._snapshot.hand_detected,
                hands_count=self._snapshot.hands_count,
                handedness=self._snapshot.handedness,
                burst_remaining=self._snapshot.burst_remaining,
                target_label=self._snapshot.target_label,
                frames_captured=self._snapshot.frames_captured,
                sequence_length=self._snapshot.sequence_length,
                feedback=self._snapshot.feedback,
                last_error=self._snapshot.last_error,
                saved_revision=self._snapshot.saved_revision,
            )

    def _run_loop(self) -> None:
        frame_counter = 0
        recorded_frames: List[np.ndarray] = []
        recorded_pose: List[np.ndarray] = []
        recorded_face: List[np.ndarray] = []

        try:
            while not self._stop_event.is_set():
                with self._lock:
                    idle_elapsed = time.monotonic() - self._last_ui_poll_time
                if idle_elapsed > self.ui_heartbeat_timeout:
                    with self._lock:
                        self._snapshot.running = False
                        self._snapshot.last_error = ""
                    break

                # Unmirrored camera read for accurate MediaPipe handedness matching datasets
                ok, bgr_frame, err_msg = self.webcam.read_frame(mirror=False)
                if not ok or bgr_frame is None:
                    with self._lock:
                        self._snapshot.running = False
                        self._snapshot.last_error = err_msg or "Camera disconnected."
                    break

                frame_counter += 1
                det_res = self.detector.process_frame(bgr_frame, draw=False)
                annotated_rgb = HandDetector.render_annotated_rgb(
                    bgr_frame,
                    det_res,
                    mirror_display=self.mirror_feed,
                    public_overlay=False,
                )

                with self._lock:
                    burst_left = self._snapshot.burst_remaining
                    target_label = self._snapshot.target_label
                    hands_mode = self.hand_mode_count
                    target_len = self._sequence_length
                    capture_mm = self._capture_multimodal
                    feedback_msg = self._snapshot.feedback

                    if burst_left > 0:
                        ready_for_sample = (
                            det_res.hand_detected
                            and (
                                (hands_mode == 2 and det_res.two_hand_landmarks is not None)
                                or (hands_mode == 1 and det_res.landmarks is not None)
                            )
                        )
                        if ready_for_sample:
                            frame_arr = (
                                det_res.two_hand_landmarks.astype(np.float32)
                                if hands_mode == 2 and det_res.two_hand_landmarks is not None
                                else det_res.landmarks.astype(np.float32)
                            )
                            recorded_frames.append(frame_arr)
                            if capture_mm and self._mm_extractor is not None:
                                rgb_raw = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                                p_v, f_v = self._mm_extractor.extract_aux_vectors(rgb_raw)
                                recorded_pose.append(p_v)
                                recorded_face.append(f_v)

                            if len(recorded_frames) >= target_len:
                                seq_arr = np.stack(recorded_frames[:target_len], axis=0)
                                pose_arr = np.stack(recorded_pose[:target_len], axis=0) if len(recorded_pose) >= target_len else None
                                face_arr = np.stack(recorded_face[:target_len], axis=0) if len(recorded_face) >= target_len else None
                                save_gesture_sample(
                                    label=target_label,
                                    sequence=seq_arr,
                                    session_id=self._session_id,
                                    signer=self._signer,
                                    lighting=self._lighting,
                                    background=self._background,
                                    signing_speed=self._signing_speed,
                                    camera_distance=self._camera_distance,
                                    handedness=self._handedness,
                                    sign_type=self._sign_type,
                                    source="admin_webcam_collector",
                                    pose_sequence=pose_arr,
                                    face_sequence=face_arr,
                                    unmirrored_anatomical=True,
                                )
                                recorded_frames.clear()
                                recorded_pose.clear()
                                recorded_face.clear()
                                burst_left -= 1
                                self._snapshot.burst_remaining = burst_left
                                self._snapshot.saved_revision += 1
                                feedback_msg = (
                                    f"Saved {target_len}-frame {hands_mode}-Hand sequence for '{target_label}'."
                                    if burst_left > 0
                                    else f"Completed recording batch for '{target_label}'!"
                                )
                                if burst_left > 0:
                                    time.sleep(0.35)
                    else:
                        if recorded_frames:
                            recorded_frames.clear()
                            recorded_pose.clear()
                            recorded_face.clear()

                    frame_jpeg, frame_data_uri = _encode_rgb_to_jpeg(annotated_rgb)
                    self._snapshot.frame_id = frame_counter
                    self._snapshot.annotated_frame_rgb = annotated_rgb
                    self._snapshot.annotated_frame_jpeg = frame_jpeg
                    self._snapshot.annotated_frame_data_uri = frame_data_uri
                    self._snapshot.hand_detected = det_res.hand_detected
                    self._snapshot.hands_count = det_res.hands_count
                    self._snapshot.handedness = det_res.handedness
                    self._snapshot.frames_captured = len(recorded_frames)
                    self._snapshot.feedback = feedback_msg

                time.sleep(0.008)
        finally:
            self.webcam.release()
            with self._lock:
                self.owner_session_id = None
                self._snapshot.running = False
                self._snapshot.annotated_frame_rgb = None
                self._snapshot.annotated_frame_jpeg = None
                self._snapshot.annotated_frame_data_uri = None
