"""
OpenCV webcam capture manager with blank-frame detection, multi-backend fallback,
session ownership tracking, and robust permission/device diagnostics.
"""

import os
from pathlib import Path
import platform
import threading
import time
from typing import List, Optional, Tuple
import uuid

import cv2
import numpy as np

from backend.config import DEFAULT_CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH


def detect_camera_backend_mode() -> str:
    """
    Determine whether live recognition should capture via local OpenCV (`local`),
    Streamlit browser-bridge over HTTPS/WSS (`browser`), or WebRTC (`webrtc`).

    Override anytime with `SIGNA_CAMERA_MODE=local|browser|webrtc`.
    """
    override = os.environ.get("SIGNA_CAMERA_MODE", "auto").strip().lower()
    if override in ("local", "opencv"):
        return "local"
    if override in ("browser", "bridge", "cloud"):
        return "browser"
    if override in ("webrtc",):
        return "webrtc"

    cloud_env_keys = (
        "STREAMLIT_SHARING_MODE",
        "SPACE_ID",
        "RENDER",
        "RAILWAY_ENVIRONMENT",
        "K_SERVICE",
        "DYNO",
        "SIGNA_PUBLIC_CLOUD",
    )
    if any(os.environ.get(key) for key in cloud_env_keys):
        return "browser"
    if Path("/mount/src").exists():
        return "browser"
    if platform.system().lower() == "linux" and not list(Path("/dev").glob("video*")):
        return "browser"
    return "local"


def is_blank_or_stalled_frame(frame: Optional[np.ndarray]) -> bool:
    """
    Detect uninitialized, shutter-blocked, or locked-driver frames.

    On Windows DirectShow, opening an already-locked camera can succeed while
    returning solid-black frames or frames containing only a few top-row noise bytes.
    """
    if frame is None or frame.size == 0:
        return True
    if frame.ndim >= 2 and frame.shape[0] > 24:
        body = frame[24:]
        if int(body.max()) == 0 and float(frame.std()) < 5.0:
            return True
    if float(frame.std()) < 0.8 and float(frame.mean()) < 1.5:
        return True
    return False


class WebcamManager:
    """Thread-safe wrapper around OpenCV VideoCapture for live webcam streaming."""

    def __init__(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self.last_error: str = ""
        self.active_backend: str = ""
        self.active_owner_id: Optional[str] = None
        self._consecutive_blank_frames: int = 0

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._cap is not None and self._cap.isOpened()

    def claim_owner(self) -> str:
        """Assign a unique session run token so orphaned loops exit cleanly."""
        token = uuid.uuid4().hex
        with self._lock:
            self.active_owner_id = token
        return token

    def is_owner(self, token: Optional[str]) -> bool:
        with self._lock:
            return token is not None and self.active_owner_id == token

    def open(self, camera_index: Optional[int] = None) -> Tuple[bool, str]:
        """
        Open the webcam using platform-appropriate OpenCV backends and verify
        that valid, non-blank video frames can be captured.

        Returns:
            (success, message)
        """
        if camera_index is not None:
            self.camera_index = int(camera_index)

        was_open = self.is_open
        self.release()
        if was_open:
            # Allow Windows DirectShow/Media Foundation drivers to finish handle teardown
            time.sleep(0.15)

        is_windows = platform.system().lower() == "windows"
        backend_candidates = (
            [
                ("DirectShow", cv2.CAP_DSHOW),
                ("Media Foundation", cv2.CAP_MSMF),
                ("Default", cv2.CAP_ANY),
            ]
            if is_windows
            else [("Default", cv2.CAP_ANY)]
        )

        saw_open = False
        saw_only_blank = False

        with self._lock:
            for backend_name, api in backend_candidates:
                cap = cv2.VideoCapture(self.camera_index, api)
                if cap is None or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    continue

                saw_open = True
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                valid_frame = None
                read_any_frame = False
                for attempt in range(24):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        read_any_frame = True
                        if not is_blank_or_stalled_frame(frame):
                            valid_frame = frame
                            break
                    # Give sensor auto-exposure / driver buffer time to produce non-black frames
                    if attempt < 23:
                        time.sleep(0.025)

                if valid_frame is not None:
                    self._cap = cap
                    self.active_backend = backend_name
                    self._consecutive_blank_frames = 0
                    self.last_error = ""
                    return True, (
                        f"Camera {self.camera_index} connected via {backend_name} "
                        f"({valid_frame.shape[1]}x{valid_frame.shape[0]})."
                    )

                if read_any_frame:
                    saw_only_blank = True
                cap.release()

            if saw_only_blank:
                self.last_error = (
                    f"Camera {self.camera_index} opened but returned blank/stalled frames. "
                    "Another app, browser tab, or background Streamlit terminal may already be "
                    "using the camera, or the laptop camera shutter/Fn privacy toggle may be closed."
                )
            elif saw_open:
                self.last_error = (
                    f"Camera {self.camera_index} was detected but failed to stream video frames. "
                    "Close any other app or terminal using the webcam, check Windows Camera Privacy "
                    "permissions, or try another Camera ID."
                )
            else:
                self.last_error = (
                    f"Unable to open camera index {self.camera_index}. "
                    "Verify that a webcam is connected, OS camera permissions are enabled, "
                    "and no other application is locking the camera."
                )
            return False, self.last_error

    def read_frame(self, mirror: bool = True) -> Tuple[bool, Optional[np.ndarray], str]:
        """
        Capture a single BGR frame from the live webcam.

        Returns:
            (success, bgr_frame, error_message)
        """
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                return False, None, "Camera is not active."

            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                self.last_error = "Lost video frame from webcam. Check camera connection."
                return False, None, self.last_error

            if is_blank_or_stalled_frame(frame):
                self._consecutive_blank_frames += 1
                if self._consecutive_blank_frames >= 30:
                    self.last_error = (
                        "Webcam feed turned blank. Another process may have claimed the camera "
                        "or the privacy shutter was closed."
                    )
                    return False, None, self.last_error
            else:
                self._consecutive_blank_frames = 0

            if mirror:
                frame = cv2.flip(frame, 1)

            return True, frame, ""

    def release(self) -> None:
        """Safely release the webcam handle and clear ownership."""
        with self._lock:
            self.active_owner_id = None
            self.active_backend = ""
            self._consecutive_blank_frames = 0
            if self._cap is not None:
                try:
                    self._cap.release()
                finally:
                    self._cap = None


def probe_available_cameras(max_indices: int = 3) -> List[int]:
    """Quickly detect working camera indices for UI selection."""
    available: List[int] = []
    is_windows = platform.system().lower() == "windows"
    for idx in range(max_indices):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if is_windows else cv2.VideoCapture(idx)
        try:
            if cap is not None and cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    available.append(idx)
        finally:
            if cap is not None:
                cap.release()
    return available
