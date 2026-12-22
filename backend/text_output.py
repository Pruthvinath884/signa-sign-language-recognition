"""
Recognized text management, temporal stability, duplicate-word prevention,
gesture release gating, recognition history logging, and optional TTS.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import threading
import time
from typing import List, Optional, Tuple
from zoneinfo import ZoneInfo

from backend.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_REQUIRE_RELEASE_BEFORE_REPEAT,
    DEFAULT_STABILITY_FRAMES,
    is_reject_label,
)


def format_event_timestamp(
    epoch_utc: float,
    tz_offset_minutes: Optional[int] = None,
    tz_name: Optional[str] = None,
) -> str:
    """Format a UTC epoch timestamp into the visitor's local HH:MM:SS clock."""
    if tz_offset_minutes is not None:
        tz = timezone(-timedelta(minutes=int(tz_offset_minutes)))
        return datetime.fromtimestamp(float(epoch_utc), tz=timezone.utc).astimezone(tz).strftime("%H:%M:%S")
    if tz_name:
        try:
            return datetime.fromtimestamp(float(epoch_utc), tz=timezone.utc).astimezone(ZoneInfo(str(tz_name))).strftime("%H:%M:%S")
        except Exception:
            pass
    return datetime.fromtimestamp(float(epoch_utc)).strftime("%H:%M:%S")


@dataclass
class RecognitionEvent:
    """Single accepted gesture recognition event."""

    timestamp: str
    gesture: str
    confidence: float
    epoch_utc: float = field(default_factory=time.time)


class TextOutputManager:
    """
    Converts stabilized gesture predictions into readable text while preventing
    duplicate token flooding when holding a gesture continuously.
    """

    def __init__(
        self,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        stability_frames: int = DEFAULT_STABILITY_FRAMES,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        require_release_before_repeat: bool = DEFAULT_REQUIRE_RELEASE_BEFORE_REPEAT,
        release_frames_required: int = 3,
        margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.stability_frames = max(1, int(stability_frames))
        self.cooldown_seconds = float(cooldown_seconds)
        self.require_release_before_repeat = bool(require_release_before_repeat)
        self.release_frames_required = max(1, int(release_frames_required))
        self.margin_threshold = float(margin_threshold)

        self.latest_raw_prediction: Optional[str] = None
        self.latest_confidence: float = 0.0
        self.latest_accepted_sign: Optional[str] = None
        self.accumulated_tokens: List[str] = []
        self.history: List[RecognitionEvent] = []

        self.stability_state: str = "Idle"
        self.feedback_message: str = "Waiting for gesture sequence..."
        self.text_revision: int = 0

        self._candidate_label: Optional[str] = None
        self._candidate_count: int = 0
        self._last_commit_label: Optional[str] = None
        self._last_commit_time: float = 0.0
        self._holding_committed_label: Optional[str] = None
        self._no_hand_release_streak: int = 0
        self._neutral_release_streak: int = 0
        self.tz_offset_minutes: Optional[int] = None

    def set_timezone_offset(self, tz_offset_minutes: Optional[int]) -> None:
        """Update visitor timezone offset (minutes west of UTC, matching JS getTimezoneOffset())."""
        if tz_offset_minutes is None:
            return
        self.tz_offset_minutes = int(tz_offset_minutes)

    def configure(
        self,
        confidence_threshold: float,
        stability_frames: int,
        cooldown_seconds: float,
        require_release_before_repeat: Optional[bool] = None,
        margin_threshold: Optional[float] = None,
    ) -> None:
        """Update stabilization parameters dynamically from UI controls."""
        self.confidence_threshold = float(confidence_threshold)
        self.stability_frames = max(1, int(stability_frames))
        self.cooldown_seconds = float(cooldown_seconds)
        if require_release_before_repeat is not None:
            self.require_release_before_repeat = bool(require_release_before_repeat)
        if margin_threshold is not None:
            self.margin_threshold = float(margin_threshold)

    def reset_candidate(self) -> None:
        """Reset candidate stability counter and track gesture release when hand leaves."""
        self._candidate_label = None
        self._candidate_count = 0
        self.latest_raw_prediction = None
        self.latest_confidence = 0.0

        self._no_hand_release_streak += 1
        self._neutral_release_streak = 0
        if self._no_hand_release_streak >= self.release_frames_required:
            self._holding_committed_label = None

        self.stability_state = "No Hand"
        self.feedback_message = "No hand detected in frame."

    def update(
        self,
        predicted_label: Optional[str],
        confidence: float,
        now_timestamp: Optional[float] = None,
        margin: float = 1.0,
    ) -> Tuple[bool, Optional[str]]:
        """
        Process a smoothed prediction through reject-class, confidence, margin,
        temporal stability, release-gating, and cooldown checks.

        Returns:
            (was_committed, committed_label)
        """
        if now_timestamp is None:
            now_timestamp = datetime.now().timestamp()

        self._no_hand_release_streak = 0
        clean_label = None if is_reject_label(predicted_label) else predicted_label
        self.latest_raw_prediction = clean_label
        self.latest_confidence = 0.0 if clean_label is None else float(confidence)

        if predicted_label is None:
            self._candidate_label = None
            self._candidate_count = 0
            self.stability_state = "Buffering"
            self.feedback_message = "Collecting landmark sequence frames..."
            return False, None

        if is_reject_label(predicted_label):
            self._candidate_label = None
            self._candidate_count = 0
            self._neutral_release_streak += 1
            if self._neutral_release_streak >= max(5, self.release_frames_required + 2):
                self._holding_committed_label = None
            self.stability_state = "Uncertain"
            self.feedback_message = "Neutral hand position — perform a supported sign clearly."
            return False, None

        if confidence < self.confidence_threshold or margin < self.margin_threshold:
            self._candidate_label = None
            self._candidate_count = 0
            if confidence < 0.55:
                self._neutral_release_streak += 1
                if self._neutral_release_streak >= max(6, self.release_frames_required + 3):
                    self._holding_committed_label = None
            else:
                self._neutral_release_streak = 0
            self.stability_state = "Uncertain"
            if margin < self.margin_threshold:
                self.feedback_message = (
                    f"Ambiguous sign ({predicted_label}: {confidence * 100:.1f}%, "
                    f"margin {margin * 100:.1f}%) — hold clearly"
                )
            else:
                self.feedback_message = (
                    f"Uncertain ({predicted_label}: {confidence * 100:.1f}% < "
                    f"{self.confidence_threshold * 100:.0f}% threshold) — hold sign clearly"
                )
            return False, None

        self._neutral_release_streak = 0

        # Prevent duplicate commits while holding the exact same gesture continuously
        if (
            self.require_release_before_repeat
            and predicted_label == self._holding_committed_label
        ):
            self.stability_state = "Holding"
            self.feedback_message = (
                f"Holding '{predicted_label}' — lower hand briefly or switch sign to continue"
            )
            return False, None

        if predicted_label == self._candidate_label:
            self._candidate_count += 1
        else:
            self._candidate_label = predicted_label
            self._candidate_count = 1

        if self._candidate_count < self.stability_frames:
            self.stability_state = "Stabilizing"
            self.feedback_message = (
                f"Stabilizing '{predicted_label}' "
                f"({self._candidate_count}/{self.stability_frames}) — {confidence * 100:.1f}%"
            )
            return False, None

        elapsed = now_timestamp - self._last_commit_time
        if predicted_label == self._last_commit_label and elapsed < self.cooldown_seconds:
            remaining = max(0.0, self.cooldown_seconds - elapsed)
            self.stability_state = "Cooldown"
            self.feedback_message = (
                f"Cooldown active for '{predicted_label}' ({remaining:.1f}s remaining)"
            )
            return False, None

        # Commit stabilized gesture
        self._commit_gesture(predicted_label, confidence, now_timestamp)
        self._candidate_count = 0
        self.stability_state = "Committed"
        self.feedback_message = f"Recognized '{predicted_label}' ({confidence * 100:.1f}%)"
        return True, predicted_label

    def _commit_gesture(self, label: str, confidence: float, timestamp_sec: float) -> None:
        self.latest_accepted_sign = label
        self._last_commit_label = label
        self._last_commit_time = timestamp_sec
        self._holding_committed_label = label

        self.accumulated_tokens.append(label)
        event = RecognitionEvent(
            timestamp=format_event_timestamp(timestamp_sec, tz_offset_minutes=self.tz_offset_minutes),
            gesture=label,
            confidence=round(float(confidence), 4),
            epoch_utc=float(timestamp_sec),
        )
        self.history.insert(0, event)
        if len(self.history) > 100:
            self.history = self.history[:100]
        self.text_revision += 1

    def get_accumulated_text(self) -> str:
        """
        Format accumulated tokens into readable text.
        Single-character alphabets join together unless separated by explicit spaces;
        multi-letter gesture words separate cleanly with spaces.
        """
        if not self.accumulated_tokens:
            return ""

        parts: List[str] = []
        for token in self.accumulated_tokens:
            if token == " ":
                if parts and not parts[-1].endswith(" "):
                    parts.append(" ")
            elif len(token) == 1 and token.isalpha():
                if parts and len(parts[-1]) > 1 and not parts[-1].endswith(" "):
                    parts.append(" ")
                parts.append(token)
            else:
                if parts and not parts[-1].endswith(" "):
                    parts.append(" ")
                parts.append(token)
        return "".join(parts).strip()

    def add_space(self) -> None:
        if self.accumulated_tokens and self.accumulated_tokens[-1] != " ":
            self.accumulated_tokens.append(" ")
            self.text_revision += 1

    def backspace(self) -> None:
        if self.accumulated_tokens:
            self.accumulated_tokens.pop()
            self._holding_committed_label = None
            self.text_revision += 1

    def clear_text_only(self) -> None:
        """Clear accumulated recognized text while preserving history entries."""
        self.accumulated_tokens.clear()
        self.latest_accepted_sign = None
        self.latest_raw_prediction = None
        self.latest_confidence = 0.0
        self._candidate_label = None
        self._candidate_count = 0
        self._last_commit_label = None
        self._last_commit_time = 0.0
        self._holding_committed_label = None
        self._no_hand_release_streak = 0
        self._neutral_release_streak = 0
        self.stability_state = "Idle"
        self.feedback_message = "Cleared output text."
        self.text_revision += 1

    def clear_history(self) -> None:
        """Clear committed recognition history list while keeping current text."""
        self.history.clear()
        self.text_revision += 1

    def clear(self) -> None:
        self.accumulated_tokens.clear()
        self.history.clear()
        self.latest_accepted_sign = None
        self.latest_raw_prediction = None
        self.latest_confidence = 0.0
        self._candidate_label = None
        self._candidate_count = 0
        self._last_commit_label = None
        self._last_commit_time = 0.0
        self._holding_committed_label = None
        self._no_hand_release_streak = 0
        self._neutral_release_streak = 0
        self.stability_state = "Idle"
        self.feedback_message = "Cleared output text."
        self.text_revision += 1


def speak_text_async(text: str) -> Tuple[bool, str]:
    """Speak recognized text offline using pyttsx3 in a background thread."""
    clean_text = (text or "").strip()
    if not clean_text:
        return False, "No recognized text available to speak."

    try:
        import pyttsx3  # noqa: F401
    except ImportError:
        return False, "Text-to-speech package 'pyttsx3' is not installed."

    def _run_tts(payload: str) -> None:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 155)
            engine.say(payload)
            engine.runAndWait()
            engine.stop()
        except Exception:
            pass

    thread = threading.Thread(target=_run_tts, args=(clean_text,), daemon=True)
    thread.start()
    return True, f"Speaking: \"{clean_text}\""
