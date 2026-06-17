"""feedback.py

Two kinds of feedback, kept together because they are the app's "output layer":

  * :class:`Speaker` - non-blocking text-to-speech using the macOS ``say``
    command on a background worker thread, so the video loop never stalls
    waiting on audio.
  * :func:`draw_overlay` - the on-screen HUD (current exercise, rep counts,
    feedback line, live measured value, a range-of-motion bar, and the
    permanent prototype disclaimer).

All visual cues are grounded in the measured value: the ROM bar position and
its colour come straight from the engine's ``progress`` and rep judgement, so
what the user sees mirrors what was actually measured.
"""

from __future__ import annotations

import queue
import subprocess
import threading
from typing import Optional

import cv2

# Colours are BGR (OpenCV convention).
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_GREEN = (60, 200, 60)
_RED = (60, 60, 220)
_AMBER = (40, 170, 235)
_PANEL = (40, 40, 40)
_BAR_BG = (70, 70, 70)

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_DISCLAIMER = "PROTOTYPE - not a medical device. Not a substitute for a licensed therapist."


class Speaker:
    """Speak short phrases without blocking the caller.

    A single worker thread consumes a small queue and shells out to macOS
    ``say``. The queue is bounded and we drop new phrases when it is full, so a
    burst of fast reps can never build an ever-growing backlog of stale audio.
    """

    def __init__(self, enabled: bool = True, max_pending: int = 2):
        self.enabled = enabled
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=max_pending)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            text = self._queue.get()
            if text is None:  # sentinel -> shut down
                break
            try:
                subprocess.run(["say", text], check=False)
            except (FileNotFoundError, OSError):
                # `say` only exists on macOS; degrade silently elsewhere so the
                # rest of the app keeps working.
                self.enabled = False

    def speak(self, text: Optional[str]) -> None:
        """Queue ``text`` to be spoken, dropping it if the queue is full."""
        if not text or not self.enabled:
            return
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            pass  # intentionally drop to stay real-time

    def close(self) -> None:
        """Stop the worker thread."""
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass


def _put_text(img, text, org, scale, color, thickness=1):
    cv2.putText(img, text, org, _FONT, scale, color, thickness, cv2.LINE_AA)


def draw_overlay(image, *, exercise_name, instruction, good_reps, total_reps,
                 feedback, value, unit, progress, visible, rep_good_flash=False,
                 keymap_hint=""):
    """Render the HUD onto ``image`` (BGR) in place.

    Args mirror the engine's :class:`~exercises.Update` plus session counters.
    ``progress`` (0..1) drives the range-of-motion bar; ``visible`` toggles a
    high-visibility "adjust your position" warning.
    """
    h, w = image.shape[:2]

    # -- top-left info panel -------------------------------------------------
    cv2.rectangle(image, (0, 0), (430, 132), _PANEL, -1)
    _put_text(image, exercise_name, (12, 26), 0.7, _WHITE, 2)
    _put_text(image, "GOOD / TOTAL", (12, 52), 0.45, (180, 180, 180), 1)
    rep_color = _GREEN if rep_good_flash else _WHITE
    _put_text(image, f"{good_reps} / {total_reps}", (12, 90), 1.1, rep_color, 2)

    if value is not None:
        shown = f"{value:.0f} {unit}" if unit == "deg" else f"{value:.2f} {unit}"
    else:
        shown = "--"
    _put_text(image, f"angle/value: {shown}", (180, 90), 0.5, _AMBER, 1)
    _put_text(image, feedback, (12, 120), 0.6, _WHITE, 2)

    # -- range-of-motion bar (right edge) -----------------------------------
    bar_x, bar_top, bar_bottom, bar_w = w - 60, 40, h - 60, 26
    cv2.rectangle(image, (bar_x, bar_top), (bar_x + bar_w, bar_bottom), _BAR_BG, -1)
    if progress is not None:
        fill_h = int((bar_bottom - bar_top) * progress)
        fill_color = _GREEN if progress >= 0.9 else _AMBER
        cv2.rectangle(image, (bar_x, bar_bottom - fill_h),
                      (bar_x + bar_w, bar_bottom), fill_color, -1)
    cv2.rectangle(image, (bar_x, bar_top), (bar_x + bar_w, bar_bottom), _WHITE, 1)
    _put_text(image, "ROM", (bar_x - 6, bar_top - 10), 0.5, _WHITE, 1)

    # -- target indicator ring (lights green in full ROM) --------------------
    ring_color = _GREEN if (progress is not None and progress >= 0.9) else _RED
    cv2.circle(image, (w - 47, 24), 12, ring_color, -1)
    cv2.circle(image, (w - 47, 24), 12, _WHITE, 1)

    # -- "not fully visible" warning ----------------------------------------
    if not visible:
        cv2.rectangle(image, (0, h // 2 - 30), (w, h // 2 + 30), _RED, -1)
        _put_text(image, "ADJUST POSITION - body part not fully visible",
                  (20, h // 2 + 8), 0.7, _WHITE, 2)

    # -- bottom band: instruction, keys, and permanent disclaimer -----------
    cv2.rectangle(image, (0, h - 62), (w, h), (20, 20, 20), -1)
    _put_text(image, instruction, (12, h - 42), 0.45, (200, 200, 200), 1)
    _put_text(image, keymap_hint, (12, h - 24), 0.45, (200, 200, 200), 1)
    _put_text(image, _DISCLAIMER, (12, h - 6), 0.4, (150, 150, 150), 1)
