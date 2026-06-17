"""exercises.py

Exercise definitions (as data) and the transparent rule-based engine that
turns a stream of landmarks into rep counts and form feedback.

Two ideas keep this honest and extensible:

1. **Everything is measured geometry.** Each exercise reduces a frame to a
   single scalar - either a *joint angle* (degrees) or a normalized *distance
   ratio*. Every rep counted and every form flag is traceable to that number
   crossing a named, documented threshold. There is no opaque "quality model".

2. **Adding an exercise = adding a config entry.** To add an exercise you append
   one :class:`Exercise` to :data:`EXERCISES`. No new branching logic is needed
   in the engine.

All tunable numbers live in the clearly marked constants block below. They are
starting points only and will need per-user / per-camera tuning, which is why
they are named constants with comments rather than inline magic numbers.

This module deliberately does NOT import mediapipe, so the engine can be
unit-tested with synthetic landmarks. Landmark indices are the stable integer
ids documented by MediaPipe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from pose_tracker import SOURCE_POSE, SOURCE_HANDS, joint_angle, euclidean

# --------------------------------------------------------------------------- #
# MediaPipe landmark indices (documented, stable integers).
# Pose: https://developers.google.com/mediapipe (Pose Landmarker)
# Hands: 21-point hand model.
# --------------------------------------------------------------------------- #
# Pose
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24

# Hands (single hand)
HAND_WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5          # base knuckle of the index finger
INDEX_TIP = 8
MIDDLE_MCP = 9         # base knuckle of the middle finger
MIDDLE_TIP = 12

# ============================================================================ #
# TUNABLE THRESHOLDS  -  adjust these per user and per camera setup.
# Angles are in degrees (0 = fully folded, 180 = fully straight).
# Ratios are dimensionless (distance normalized by hand size; see below).
# ============================================================================ #

# How the thresholds relate (read this before tuning):
#   * "DETECT" thresholds (relaxed/contracted) are LOOSE. They define the two
#     zones whose round-trip (relaxed -> contracted -> relaxed) counts as one
#     repetition attempt. There is a deliberate gap between them (hysteresis) so
#     small jitter never double-counts.
#   * "ROM_TARGET" thresholds are STRICT and sit beyond the detect zones. A
#     counted rep is judged "good" only if the measured peak passed them. This
#     is why a half-range rep is counted AND flagged ("go further") instead of
#     silently ignored.
#
# --- Visibility / confidence -------------------------------------------------
# A pose landmark must report at least this visibility to be trusted. Below it
# we refuse to measure rather than emit a garbage angle.
MIN_VISIBILITY = 0.6

# --- Elbow flexion / extension (Pose: shoulder-elbow-wrist) ------------------
# Angle: ~180 deg = arm straight, smaller = more bent (this metric DECREASES
# from relaxed to contracted).
ELBOW_DETECT_STRAIGHT = 130.0    # deg: loose - arm "straightish", arms next rep
ELBOW_DETECT_BENT = 70.0     # rep won't count until you bend past here
ELBOW_ROM_FLEX_TARGET = 60.0 # must bend a bit further to be a GOOD rep
ELBOW_ROM_EXTEND_TARGET = 150.0  # deg: STRICT - must start from this straight (>=)
# Form: the elbow should not swing forward/back. We track how far the elbow
# drifts horizontally relative to the shoulder over a rep, as a fraction of
# frame width.
ELBOW_STABILITY_MAX_DRIFT = 0.10

# --- Shoulder abduction (Pose: hip-shoulder-elbow) ---------------------------
# Arm hanging down -> small angle; arm raised out to the side -> large angle
# (this metric INCREASES from relaxed to contracted).
SHOULDER_DETECT_DOWN = 45.0      # deg: loose - arm lowered, arms next rep
SHOULDER_DETECT_UP = 80.0        # deg: loose - arm is being raised (counts attempt)
SHOULDER_ROM_RAISE_TARGET = 90.0 # deg: STRICT - must raise at least this far (>=)
SHOULDER_ROM_LOWER_TARGET = 40.0 # deg: STRICT - must lower at least this far (<=)
# Form: don't lean the torso to cheat the lift. Track shoulder horizontal sway
# relative to the hip over a rep, as a fraction of frame width.
TORSO_STABILITY_MAX_SWAY = 0.08

# --- Finger pinch (Hands: thumb tip <-> index tip) ---------------------------
# Measured as distance(thumb_tip, index_tip) divided by hand size
# (distance from wrist to middle-finger knuckle) so it is invariant to how far
# the hand is from the camera. Open hand -> large ratio; pinch -> small ratio
# (this metric DECREASES from relaxed to contracted).
PINCH_DETECT_OPEN = 0.45         # ratio: loose - hand open, arms next rep
PINCH_DETECT_CLOSED = 0.30       # ratio: loose - fingers closing (counts attempt)
PINCH_ROM_CLOSE_TARGET = 0.20    # ratio: STRICT - must pinch at least this far (<=)
PINCH_ROM_OPEN_TARGET = 0.50     # ratio: STRICT - must open at least this far (>=)


# --------------------------------------------------------------------------- #
# Config dataclasses.
# --------------------------------------------------------------------------- #
KIND_ANGLE = "angle"
KIND_DISTANCE_RATIO = "distance_ratio"


@dataclass(frozen=True)
class Measurement:
    """How to reduce a frame to the exercise's single scalar value.

    For ``KIND_ANGLE`` ``points`` is three landmark indices (a, vertex, c).
    For ``KIND_DISTANCE_RATIO`` ``points`` is two endpoints whose distance is
    divided by the distance between ``normalize_by`` (a stable body segment),
    making the value scale-invariant.
    """
    kind: str
    source: str
    points: Tuple[int, ...]
    normalize_by: Optional[Tuple[int, int]] = None


@dataclass(frozen=True)
class FormRule:
    """A transparent stability rule.

    Tracks the offset of ``landmark`` relative to ``reference`` along ``axis``
    over the course of a rep and flags the rep if that offset's range (max -
    min, expressed as a fraction of frame width) exceeds ``max_range``.
    Every flag is therefore explainable as "joint X moved Y > limit".
    """
    name: str
    source: str
    landmark: int
    reference: int
    axis: str          # 'x' or 'y'
    max_range: float
    message: str


@dataclass(frozen=True)
class Exercise:
    """A complete exercise definition.

    The rep cycle is defined by two LOOSE detection zones along the measured
    value: ``relaxed_value`` (start position) and ``contracted_value`` (active
    position). One rep = a full round trip relaxed -> contracted -> relaxed, so
    the true peak of the movement is always captured before we judge it.

    Quality is judged against two STRICT range-of-motion targets:
    ``rom_active_target`` (how far into the active position the peak reached) and
    ``rom_relaxed_target`` (how fully the start position was reached during the
    relaxed phase of the cycle). Because these sit beyond the detection zones, a
    short rep is still counted but flagged rather than silently dropped.
    """
    key: str                      # keyboard key to select it
    name: str
    body_part: str                # human phrase for "not visible" prompts
    measurement: Measurement
    relaxed_value: float
    contracted_value: float
    rom_active_target: float
    rom_relaxed_target: float
    unit: str                     # "deg" or "ratio" (display only)
    active_cue: str               # spoken/shown when range to active is short
    relaxed_cue: str              # spoken/shown when failing to return
    instruction: str
    form_rules: Tuple[FormRule, ...] = ()

    @property
    def decreasing(self) -> bool:
        """True if the measured value goes DOWN from relaxed to contracted."""
        return self.relaxed_value > self.contracted_value

    def in_relaxed_zone(self, value: float) -> bool:
        return value >= self.relaxed_value if self.decreasing else value <= self.relaxed_value

    def in_contracted_zone(self, value: float) -> bool:
        return value <= self.contracted_value if self.decreasing else value >= self.contracted_value

    def progress(self, value: float) -> float:
        """Map ``value`` to 0..1 from relaxed (0) to contracted (1)."""
        span = self.contracted_value - self.relaxed_value
        if span == 0:
            return 0.0
        return _clamp((value - self.relaxed_value) / span, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Engine result type.
# --------------------------------------------------------------------------- #
@dataclass
class Update:
    """The outcome of feeding one frame to an :class:`ExerciseSession`."""
    visible: bool                 # could we measure this frame at all?
    value: Optional[float]        # the measured scalar (deg or ratio)
    progress: Optional[float]     # 0..1 toward the contracted position
    message: str                  # current on-screen feedback line
    rep_counted: bool = False     # a rep finished this frame
    rep_good: bool = False        # ...and it met all ROM + form rules
    speak: Optional[str] = None   # text to speak (None = stay silent)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# --------------------------------------------------------------------------- #
# The engine: one ExerciseSession per exercise, holding live counters.
# --------------------------------------------------------------------------- #
class ExerciseSession:
    """Stateful rep counter and form checker for a single exercise.

    The state machine is intentionally tiny and fully inspectable:
      * Enter the relaxed zone   -> stage = "relaxed".
      * Enter the contracted zone while stage == "relaxed" -> count a rep,
        evaluate ROM + form, then open a fresh rep window.
    """

    def __init__(self, exercise: Exercise):
        self.ex = exercise
        self.reset()

    def reset(self) -> None:
        """Clear all counters and rep-window tracking (new session)."""
        self.total_reps = 0
        self.good_reps = 0
        # stage is None until we first see the relaxed start position.
        self.stage: Optional[str] = None
        self.current_value: Optional[float] = None
        self.current_message = "Get into the start position"
        self._begin_cycle()

    def _begin_cycle(self) -> None:
        """Start tracking a fresh rep cycle (relaxed phase first)."""
        # Peaks are tracked per phase so each end of the motion is judged
        # against the data from the phase it belongs to.
        self._relaxed_min = float("inf")   # extremes seen during the relaxed phase
        self._relaxed_max = float("-inf")
        self._active_min = float("inf")    # extremes seen during the contracted phase
        self._active_max = float("-inf")
        # Form-rule offset extremes are accumulated across the whole cycle.
        self._rule_extents = {r.name: [float("inf"), float("-inf")] for r in self.ex.form_rules}

    # -- measurement -------------------------------------------------------- #
    def _measure(self, landmarks) -> Optional[float]:
        """Compute the exercise's scalar value, or None if not measurable."""
        m = self.ex.measurement
        pts = [landmarks.get(m.source, i) for i in m.points]
        if any(p is None or p[2] < MIN_VISIBILITY for p in pts):
            return None

        if m.kind == KIND_ANGLE:
            a, b, c = pts[0], pts[1], pts[2]
            return joint_angle((a[0], a[1]), (b[0], b[1]), (c[0], c[1]))

        if m.kind == KIND_DISTANCE_RATIO:
            raw = euclidean((pts[0][0], pts[0][1]), (pts[1][0], pts[1][1]))
            n0 = landmarks.get(m.source, m.normalize_by[0])
            n1 = landmarks.get(m.source, m.normalize_by[1])
            if n0 is None or n1 is None:
                return None
            scale = euclidean((n0[0], n0[1]), (n1[0], n1[1]))
            if scale < 1e-6:
                return None
            return raw / scale

        raise ValueError(f"Unknown measurement kind: {m.kind!r}")

    def _rule_offset(self, rule: FormRule, landmarks) -> Optional[float]:
        """Return the rule's relative offset as a fraction of frame width."""
        a = landmarks.get(rule.source, rule.landmark)
        b = landmarks.get(rule.source, rule.reference)
        if a is None or b is None:
            return None
        delta = (a[0] - b[0]) if rule.axis == "x" else (a[1] - b[1])
        width = getattr(landmarks, "width", 1) or 1
        return delta / width

    # -- per-frame update --------------------------------------------------- #
    def update(self, landmarks) -> Update:
        """Feed one frame of landmarks; return what happened.

        State machine (only three states, fully inspectable):
          * ``None``        -> wait until the relaxed start position is seen.
          * ``"relaxed"``   -> track the relaxed-phase extremes; when the
            contracted zone is entered, move to ``"contracted"``.
          * ``"contracted"``-> track the active-phase extremes; when the relaxed
            zone is re-entered, the cycle is complete: count and judge the rep.
        """
        value = self._measure(landmarks)
        if value is None:
            # Honest failure mode: we cannot measure, so we count nothing and
            # ask the user to fix their position instead of inventing a number.
            self.current_message = f"Make sure your {self.ex.body_part} is fully in view"
            return Update(visible=False, value=None, progress=None,
                          message=self.current_message)

        self.current_value = value
        in_relaxed = self.ex.in_relaxed_zone(value)
        in_contracted = self.ex.in_contracted_zone(value)

        # Accumulate form-rule offsets across the whole cycle (once started).
        if self.stage is not None:
            for rule in self.ex.form_rules:
                off = self._rule_offset(rule, landmarks)
                if off is not None:
                    ext = self._rule_extents[rule.name]
                    ext[0] = min(ext[0], off)
                    ext[1] = max(ext[1], off)

        rep_counted = rep_good = False
        speak = None

        if self.stage is None:
            if in_relaxed:
                self.stage = "relaxed"
                self._begin_cycle()
                self._track_relaxed(value)
        elif self.stage == "relaxed":
            self._track_relaxed(value)
            if in_contracted:
                self.stage = "contracted"
                self._track_active(value)
        elif self.stage == "contracted":
            self._track_active(value)
            if in_relaxed:
                # Full cycle finished -> count and judge this rep.
                self.total_reps += 1
                rep_good, message, speak = self._evaluate_rep()
                rep_counted = True
                if rep_good:
                    self.good_reps += 1
                self.current_message = message
                # Open the next cycle, seeding the new relaxed phase with `value`.
                self.stage = "relaxed"
                self._begin_cycle()
                self._track_relaxed(value)

        return Update(
            visible=True,
            value=value,
            progress=self.ex.progress(value),
            message=self.current_message,
            rep_counted=rep_counted,
            rep_good=rep_good,
            speak=speak,
        )

    def _track_relaxed(self, value: float) -> None:
        self._relaxed_min = min(self._relaxed_min, value)
        self._relaxed_max = max(self._relaxed_max, value)

    def _track_active(self, value: float) -> None:
        self._active_min = min(self._active_min, value)
        self._active_max = max(self._active_max, value)

    # -- rep judgement (transparent, threshold-by-threshold) ---------------- #
    def _evaluate_rep(self) -> Tuple[bool, str, Optional[str]]:
        """Judge the just-finished rep against ROM and form thresholds.

        Returns ``(is_good, message, speak_text)``. The first failing check
        wins, so feedback is specific and actionable. Every decision traces to
        one measured peak versus one named threshold.
        """
        ex = self.ex
        if ex.decreasing:
            # Smaller value = more contracted; larger = more relaxed.
            reached_active = self._active_min <= ex.rom_active_target
            returned = self._relaxed_max >= ex.rom_relaxed_target
        else:
            reached_active = self._active_max >= ex.rom_active_target
            returned = self._relaxed_min <= ex.rom_relaxed_target

        if not reached_active:
            return False, ex.active_cue, ex.active_cue
        if not returned:
            return False, ex.relaxed_cue, ex.relaxed_cue

        for rule in self.ex.form_rules:
            lo, hi = self._rule_extents[rule.name]
            if lo == float("inf"):
                continue  # rule landmarks never seen this rep; can't judge it
            if (hi - lo) > rule.max_range:
                return False, rule.message, rule.message

        return True, f"Good rep ({self.good_reps + 1})", "Good rep"


# ============================================================================ #
# THE EXERCISE CATALOG.
# Add a new exercise by appending one Exercise() here - no engine changes.
# ============================================================================ #
EXERCISES: List[Exercise] = [
    Exercise(
        key="1",
        name="Elbow Flexion / Extension",
        body_part="left arm (shoulder, elbow, wrist)",
        measurement=Measurement(
            kind=KIND_ANGLE,
            source=SOURCE_POSE,
            points=(L_SHOULDER, L_ELBOW, L_WRIST),
        ),
        relaxed_value=ELBOW_DETECT_STRAIGHT,
        contracted_value=ELBOW_DETECT_BENT,
        rom_active_target=ELBOW_ROM_FLEX_TARGET,
        rom_relaxed_target=ELBOW_ROM_EXTEND_TARGET,
        unit="deg",
        active_cue="Bend your elbow further",
        relaxed_cue="Straighten your arm fully",
        instruction="Sit side-on. Slowly bend and straighten your elbow.",
        form_rules=(
            FormRule(
                name="elbow_stability",
                source=SOURCE_POSE,
                landmark=L_ELBOW,
                reference=L_SHOULDER,
                axis="x",
                max_range=ELBOW_STABILITY_MAX_DRIFT,
                message="Keep your elbow still",
            ),
        ),
    ),
    Exercise(
        key="2",
        name="Shoulder Abduction",
        body_part="left side (hip, shoulder, elbow)",
        measurement=Measurement(
            kind=KIND_ANGLE,
            source=SOURCE_POSE,
            points=(L_HIP, L_SHOULDER, L_ELBOW),
        ),
        relaxed_value=SHOULDER_DETECT_DOWN,
        contracted_value=SHOULDER_DETECT_UP,
        rom_active_target=SHOULDER_ROM_RAISE_TARGET,
        rom_relaxed_target=SHOULDER_ROM_LOWER_TARGET,
        unit="deg",
        active_cue="Raise your arm higher",
        relaxed_cue="Lower your arm all the way down",
        instruction="Face the camera. Raise your straight arm out to the side, then lower.",
        form_rules=(
            FormRule(
                name="torso_stability",
                source=SOURCE_POSE,
                landmark=L_SHOULDER,
                reference=L_HIP,
                axis="x",
                max_range=TORSO_STABILITY_MAX_SWAY,
                message="Keep your torso upright (don't lean)",
            ),
        ),
    ),
    Exercise(
        key="3",
        name="Finger Pinch (open/close)",
        body_part="hand",
        measurement=Measurement(
            kind=KIND_DISTANCE_RATIO,
            source=SOURCE_HANDS,
            points=(THUMB_TIP, INDEX_TIP),
            normalize_by=(HAND_WRIST, MIDDLE_MCP),
        ),
        relaxed_value=PINCH_DETECT_OPEN,
        contracted_value=PINCH_DETECT_CLOSED,
        rom_active_target=PINCH_ROM_CLOSE_TARGET,
        rom_relaxed_target=PINCH_ROM_OPEN_TARGET,
        unit="ratio",
        active_cue="Pinch thumb and finger together",
        relaxed_cue="Open your hand fully",
        instruction="Hold your open hand up to the camera. Pinch thumb to index finger, then release.",
        form_rules=(),
    ),
]


def exercise_by_key(key: str) -> Optional[Exercise]:
    """Return the exercise bound to ``key`` (e.g. '1'), or None."""
    for ex in EXERCISES:
        if ex.key == key:
            return ex
    return None
