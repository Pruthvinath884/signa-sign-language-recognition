"""
MediaPipe hand detection and 21-landmark extraction module.

Supports both single-hand (1x21x3) and two-hand (2x21x3, deterministic Left/Right
slot ordering) extraction using MediaPipe Tasks Vision HandLandmarker, with
automatic fallback to legacy mp.solutions.hands when available.
"""

from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import threading
import time
from typing import List, Optional, Tuple
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

from backend.config import HAND_LANDMARKER_TASK_FILE, NUM_HAND_LANDMARKS

HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Canonical 21-landmark bone connections for a single hand
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky finger
    (5, 9), (9, 13), (13, 17),             # Palm arch
]

FINGERTIP_INDICES = {4, 8, 12, 16, 20}


@dataclass
class HandDetectionResult:
    """Container for per-frame 1-hand and 2-hand MediaPipe landmark extraction."""

    hand_detected: bool
    landmarks: Optional[np.ndarray]  # Primary hand shape (21, 3) for 1-hand compatibility
    two_hand_landmarks: Optional[np.ndarray] = None  # Shape (2, 21, 3): [0]=Left, [1]=Right
    detected_hands: List[np.ndarray] = field(default_factory=list)
    hands_count: int = 0
    annotated_frame_rgb: Optional[np.ndarray] = None
    handedness: str = "None"
    handedness_list: List[str] = field(default_factory=list)
    detection_confidence: float = 0.0
    error_message: str = ""


_TASK_DOWNLOAD_LOCK = threading.Lock()


def ensure_hand_landmarker_task(model_path: Path = HAND_LANDMARKER_TASK_FILE) -> Path:
    """Download the official MediaPipe hand_landmarker.task bundle safely with temp fallback."""
    model_path = Path(model_path)
    fallback_path = Path(tempfile.gettempdir()) / "signa_models" / model_path.name
    for candidate in (model_path, fallback_path):
        if candidate.exists() and candidate.stat().st_size > 1_000_000:
            return candidate

    with _TASK_DOWNLOAD_LOCK:
        for candidate in (model_path, fallback_path):
            if candidate.exists() and candidate.stat().st_size > 1_000_000:
                return candidate

        dest = model_path
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            probe = dest.parent / ".write_probe"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
        except OSError:
            dest = fallback_path
            dest.parent.mkdir(parents=True, exist_ok=True)

        tmp_dest = dest.with_suffix(".task.tmp")
        with urllib.request.urlopen(HAND_LANDMARKER_MODEL_URL, timeout=30) as resp:
            tmp_dest.write_bytes(resp.read())
        tmp_dest.replace(dest)
        return dest


class HandDetector:
    """
    Detects up to 2 hands in live video frames and extracts 21 (x, y, z) landmarks per hand.
    """

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.48,
        min_presence_confidence: float = 0.42,
        min_tracking_confidence: float = 0.42,
        task_model_path: Path = HAND_LANDMARKER_TASK_FILE,
    ) -> None:
        self.max_num_hands = max(1, min(2, int(max_num_hands)))
        self.min_detection_confidence = min_detection_confidence
        self.min_presence_confidence = min_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.task_model_path = Path(task_model_path)

        self._use_tasks_api = hasattr(mp, "tasks") and not hasattr(mp, "solutions")
        self._landmarker = None
        self._legacy_hands = None
        self._last_timestamp_ms: int = 0
        self._lock = threading.RLock()
        self.init_error: str = ""

        self._initialize_backend()

    def _initialize_backend(self) -> None:
        try:
            if hasattr(mp, "tasks"):
                from mediapipe.tasks.python import vision
                from mediapipe.tasks.python.core import base_options

                bundle_path = ensure_hand_landmarker_task(self.task_model_path)
                cpu_delegate = getattr(getattr(base_options.BaseOptions, "Delegate", None), "CPU", None)
                bo_kwargs = {"model_asset_path": str(bundle_path)}
                if cpu_delegate is not None:
                    bo_kwargs["delegate"] = cpu_delegate
                options = vision.HandLandmarkerOptions(
                    base_options=base_options.BaseOptions(**bo_kwargs),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=self.max_num_hands,
                    min_hand_detection_confidence=self.min_detection_confidence,
                    min_hand_presence_confidence=self.min_presence_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._landmarker = vision.HandLandmarker.create_from_options(options)
                self._use_tasks_api = True
                # Pre-warm XNNPACK delegate once at init so the first webcam frame renders fast
                warm_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.zeros((240, 320, 3), dtype=np.uint8),
                )
                self._landmarker.detect_for_video(warm_img, self._next_monotonic_timestamp_ms())
            elif hasattr(mp, "solutions"):
                self._legacy_hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=self.max_num_hands,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._use_tasks_api = False
            else:
                self.init_error = "Unsupported MediaPipe installation: neither tasks nor solutions API found."
        except Exception as exc:
            self.init_error = f"Failed to initialize MediaPipe HandLandmarker: {exc}"

    def set_max_num_hands(self, max_num_hands: int) -> None:
        """Dynamically reconfigure detector between 1-hand and 2-hand tracking cleanly across threads."""
        target = max(1, min(2, int(max_num_hands)))
        with self._lock:
            if target == self.max_num_hands and not self.init_error:
                return
            self.close()
            self.max_num_hands = target
            self._last_timestamp_ms = 0
            self.init_error = ""
            self._initialize_backend()

    def _next_monotonic_timestamp_ms(self) -> int:
        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._last_timestamp_ms:
            now_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now_ms
        return now_ms

    @staticmethod
    def _assign_hand_slots(
        hands_coords: List[np.ndarray],
        hands_labels: List[str],
    ) -> np.ndarray:
        """
        Place up to 2 detected hands into deterministic slots:
          slot 0 = Left hand, slot 1 = Right hand.
        If handedness labels collide, fill the remaining open slot cleanly.
        """
        slots = np.zeros((2, NUM_HAND_LANDMARKS, 3), dtype=np.float32)
        occupied = [False, False]

        for coords, label in zip(hands_coords[:2], hands_labels[:2]):
            lower = label.lower()
            preferred = 0 if "left" in lower else 1
            if not occupied[preferred]:
                slots[preferred] = coords
                occupied[preferred] = True
            else:
                other = 1 - preferred
                if not occupied[other]:
                    slots[other] = coords
                    occupied[other] = True
        return slots

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        draw: bool = True,
        public_overlay: bool = False,
    ) -> HandDetectionResult:
        """
        Process a BGR OpenCV frame, extract 1-hand and 2-hand 21-point landmarks,
        and optionally draw clean overlays onto an RGB frame.
        """
        if bgr_frame is None or bgr_frame.size == 0:
            empty = np.zeros((480, 640, 3), dtype=np.uint8)
            return HandDetectionResult(
                hand_detected=False,
                landmarks=None,
                two_hand_landmarks=None,
                hands_count=0,
                annotated_frame_rgb=empty,
                error_message="Received empty camera frame.",
            )

        rgb_frame = np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))

        if self.init_error:
            return HandDetectionResult(
                hand_detected=False,
                landmarks=None,
                two_hand_landmarks=None,
                hands_count=0,
                annotated_frame_rgb=rgb_frame,
                error_message=self.init_error,
            )

        detected_hands: List[np.ndarray] = []
        handedness_list: List[str] = []
        det_confs: List[float] = []

        try:
            with self._lock:
                if self._use_tasks_api and self._landmarker is not None:
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    ts_ms = self._next_monotonic_timestamp_ms()
                    result = self._landmarker.detect_for_video(mp_image, ts_ms)

                    if result.hand_landmarks:
                        for idx, hand_lms in enumerate(result.hand_landmarks[:2]):
                            arr = np.array(
                                [[lm.x, lm.y, lm.z] for lm in hand_lms],
                                dtype=np.float32,
                            )
                            if arr.shape == (NUM_HAND_LANDMARKS, 3):
                                detected_hands.append(arr)
                                if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                                    handedness_list.append(result.handedness[idx][0].category_name)
                                    det_confs.append(float(result.handedness[idx][0].score))
                                else:
                                    handedness_list.append("Right" if idx == 0 else "Left")
                                    det_confs.append(0.0)
                elif self._legacy_hands is not None:
                    result = self._legacy_hands.process(rgb_frame)
                    if result.multi_hand_landmarks:
                        for idx, hand_lms in enumerate(result.multi_hand_landmarks[:2]):
                            arr = np.array(
                                [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark],
                                dtype=np.float32,
                            )
                            if arr.shape == (NUM_HAND_LANDMARKS, 3):
                                detected_hands.append(arr)
                                if result.multi_handedness and idx < len(result.multi_handedness):
                                    cls = result.multi_handedness[idx].classification[0]
                                    handedness_list.append(cls.label)
                                    det_confs.append(float(cls.score))
                                else:
                                    handedness_list.append("Right" if idx == 0 else "Left")
                                    det_confs.append(0.0)
        except Exception as exc:
            return HandDetectionResult(
                hand_detected=False,
                landmarks=None,
                two_hand_landmarks=None,
                hands_count=0,
                annotated_frame_rgb=rgb_frame,
                error_message=f"Hand detection error: {exc}",
            )

        hands_count = len(detected_hands)
        hand_detected = hands_count > 0

        # Prefer Right hand (or highest-confidence first hand) as primary 1-hand output
        primary_landmarks: Optional[np.ndarray] = None
        primary_handedness = "None"
        if hand_detected:
            primary_idx = 0
            for idx, lbl in enumerate(handedness_list):
                if "right" in lbl.lower():
                    primary_idx = idx
                    break
            primary_landmarks = detected_hands[primary_idx]
            primary_handedness = handedness_list[primary_idx]

        two_hand_arr = (
            self._assign_hand_slots(detected_hands, handedness_list)
            if hand_detected
            else None
        )

        annotated_rgb = rgb_frame
        if draw:
            self.draw_overlay_inplace(
                annotated_rgb,
                detected_hands,
                handedness_list,
                public_overlay=public_overlay,
            )

        return HandDetectionResult(
            hand_detected=hand_detected,
            landmarks=primary_landmarks,
            two_hand_landmarks=two_hand_arr,
            detected_hands=detected_hands,
            hands_count=hands_count,
            annotated_frame_rgb=annotated_rgb,
            handedness=", ".join(handedness_list) if hand_detected else "None",
            handedness_list=handedness_list,
            detection_confidence=max(det_confs) if det_confs else 0.0,
        )

    @classmethod
    def render_annotated_rgb(
        cls,
        bgr_frame: np.ndarray,
        det_res: Optional[HandDetectionResult],
        mirror_display: bool = False,
        public_overlay: bool = False,
    ) -> np.ndarray:
        """
        Convert raw unmirrored BGR frame to RGB, optionally mirror ONLY for selfie UI preview
        (updating landmark display x -> 1.0 - x so skeletons align without flipping MediaPipe handedness),
        and draw clean upright overlays.
        """
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        if mirror_display:
            rgb = cv2.flip(rgb, 1)

        hands_list: List[np.ndarray] = []
        labels_list: List[str] = []
        if det_res is not None and det_res.hand_detected:
            if det_res.detected_hands:
                hands_list = [h.copy() for h in det_res.detected_hands]
                labels_list = list(det_res.handedness_list)
            elif det_res.two_hand_landmarks is not None:
                if float(np.max(np.abs(det_res.two_hand_landmarks[0]))) > 1e-7:
                    hands_list.append(det_res.two_hand_landmarks[0].copy())
                    labels_list.append("Left")
                if float(np.max(np.abs(det_res.two_hand_landmarks[1]))) > 1e-7:
                    hands_list.append(det_res.two_hand_landmarks[1].copy())
                    labels_list.append("Right")
            elif det_res.landmarks is not None:
                hands_list.append(det_res.landmarks.copy())
                labels_list.append(det_res.handedness)

            if mirror_display:
                for h_arr in hands_list:
                    h_arr[:, 0] = 1.0 - h_arr[:, 0]

        cls.draw_overlay_inplace(
            rgb,
            hands_list,
            labels_list,
            public_overlay=public_overlay,
        )
        return rgb

    @classmethod
    def draw_overlay_inplace(
        cls,
        rgb_image: np.ndarray,
        detected_hands: List[np.ndarray],
        handedness_list: List[str],
        public_overlay: bool = False,
    ) -> None:
        """Draw clean tracking feedback or 21-point landmarks onto an RGB frame."""
        if public_overlay:
            if detected_hands:
                cls._draw_public_hand_boxes_rgb(rgb_image, detected_hands)
            return

        if not detected_hands:
            cls._draw_no_hand_overlay_rgb(rgb_image)
            return

        for idx, (landmarks, label) in enumerate(zip(detected_hands, handedness_list)):
            is_left = "left" in label.lower()
            cls._draw_landmarks_rgb(rgb_image, landmarks, label, alternate_palette=is_left and idx >= 0 and len(detected_hands) > 1)

    @staticmethod
    def _draw_public_hand_boxes_rgb(
        rgb_image: np.ndarray,
        detected_hands: List[np.ndarray],
    ) -> None:
        """Draw clean, minimal corner brackets around detected hands for public visitors."""
        h, w, _ = rgb_image.shape
        color = (0, 159, 154)
        for landmarks in detected_hands:
            xs = [int(np.clip(landmarks[i, 0] * w, 0, w - 1)) for i in range(NUM_HAND_LANDMARKS)]
            ys = [int(np.clip(landmarks[i, 1] * h, 0, h - 1)) for i in range(NUM_HAND_LANDMARKS)]
            pad = 18
            x1, y1 = max(0, min(xs) - pad), max(0, min(ys) - pad)
            x2, y2 = min(w - 1, max(xs) + pad), min(h - 1, max(ys) + pad)
            arm = max(14, min(26, (x2 - x1) // 4, (y2 - y1) // 4))
            # Top-left
            cv2.line(rgb_image, (x1, y1), (x1 + arm, y1), color, 3, cv2.LINE_AA)
            cv2.line(rgb_image, (x1, y1), (x1, y1 + arm), color, 3, cv2.LINE_AA)
            # Top-right
            cv2.line(rgb_image, (x2, y1), (x2 - arm, y1), color, 3, cv2.LINE_AA)
            cv2.line(rgb_image, (x2, y1), (x2, y1 + arm), color, 3, cv2.LINE_AA)
            # Bottom-left
            cv2.line(rgb_image, (x1, y2), (x1 + arm, y2), color, 3, cv2.LINE_AA)
            cv2.line(rgb_image, (x1, y2), (x1, y2 - arm), color, 3, cv2.LINE_AA)
            # Bottom-right
            cv2.line(rgb_image, (x2, y2), (x2 - arm, y2), color, 3, cv2.LINE_AA)
            cv2.line(rgb_image, (x2, y2), (x2, y2 - arm), color, 3, cv2.LINE_AA)

    @staticmethod
    def _draw_landmarks_rgb(
        rgb_image: np.ndarray,
        landmarks: np.ndarray,
        handedness_label: str,
        alternate_palette: bool = False,
    ) -> None:
        """Draw crisp cyan/teal 21-point hand skeleton and bounding box onto RGB image."""
        h, w, _ = rgb_image.shape
        pts: List[Tuple[int, int]] = []
        for idx in range(NUM_HAND_LANDMARKS):
            px = int(np.clip(landmarks[idx, 0] * w, 0, w - 1))
            py = int(np.clip(landmarks[idx, 1] * h, 0, h - 1))
            pts.append((px, py))

        line_color = (14, 165, 233) if not alternate_palette else (20, 184, 166)
        joint_color = (2, 132, 199) if not alternate_palette else (15, 118, 110)
        tip_color = (13, 148, 136) if not alternate_palette else (3, 105, 161)

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pad = 18
        x1, y1 = max(0, min(xs) - pad), max(0, min(ys) - pad)
        x2, y2 = min(w - 1, max(xs) + pad), min(h - 1, max(ys) + pad)

        cv2.rectangle(rgb_image, (x1, y1), (x2, y2), line_color, 2, cv2.LINE_AA)

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                rgb_image,
                pts[start_idx],
                pts[end_idx],
                line_color,
                2,
                cv2.LINE_AA,
            )

        for idx, (px, py) in enumerate(pts):
            if idx == 0:
                cv2.circle(rgb_image, (px, py), 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(rgb_image, (px, py), 5, (15, 23, 42), -1, cv2.LINE_AA)
                cv2.circle(rgb_image, (px, py), 7, line_color, 2, cv2.LINE_AA)
            elif idx in FINGERTIP_INDICES:
                cv2.circle(rgb_image, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(rgb_image, (px, py), 4, tip_color, -1, cv2.LINE_AA)
            else:
                cv2.circle(rgb_image, (px, py), 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(rgb_image, (px, py), 3, joint_color, -1, cv2.LINE_AA)

        badge_text = f"{handedness_label} Hand | 21 pts"
        cv2.rectangle(
            rgb_image,
            (x1, max(0, y1 - 24)),
            (min(w - 1, x1 + 190), y1),
            joint_color,
            -1,
        )
        cv2.putText(
            rgb_image,
            badge_text,
            (x1 + 6, max(15, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_no_hand_overlay_rgb(rgb_image: np.ndarray) -> None:
        """Draw a subtle status strip using ROI blending (avoids copying the full frame)."""
        h, w, _ = rgb_image.shape
        x1, y1 = 12, 12
        x2, y2 = min(w - 1, 325), min(h - 1, 46)
        if x2 <= x1 or y2 <= y1:
            return
        roi = rgb_image[y1:y2, x1:x2]
        white_patch = np.full_like(roi, 255)
        cv2.addWeighted(white_patch, 0.85, roi, 0.15, 0, dst=roi)
        cv2.rectangle(rgb_image, (x1, y1), (x2, y2), (203, 213, 225), 1, cv2.LINE_AA)
        cv2.putText(
            rgb_image,
            "No hand detected - show hand to camera",
            (22, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (51, 65, 85),
            1,
            cv2.LINE_AA,
        )

    def close(self) -> None:
        """Release MediaPipe detector resources safely."""
        with self._lock:
            if self._landmarker is not None:
                try:
                    self._landmarker.close()
                finally:
                    self._landmarker = None
            if self._legacy_hands is not None:
                try:
                    self._legacy_hands.close()
                finally:
                    self._legacy_hands = None
