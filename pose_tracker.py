"""pose_tracker.py

Thin wrapper around MediaPipe's Pose and Hands solutions plus the pure
geometry helpers the rest of the app relies on.

Responsibilities (kept deliberately small):
  * Run a frame through MediaPipe Pose and/or Hands.
  * Expose extracted landmarks through one uniform accessor (`Landmarks.get`)
    so the exercise engine never has to know which MediaPipe solution a
    landmark came from.
  * Provide the two geometry primitives every exercise is built on:
    `joint_angle` (degrees) and `euclidean` (distance).

Design note on coordinates
---------------------------
MediaPipe returns landmark coordinates normalized to the image as `x in
[0, 1]` (divided by width) and `y in [0, 1]` (divided by height). Because the
x and y axes are normalized by *different* denominators, computing an angle
directly from those values distorts it on non-square frames. We therefore
convert to pixel coordinates before doing any geometry, which yields true
on-screen angles. Distances that are later turned into ratios (e.g. the pinch
measurement) cancel the pixel units out, so they stay scale-invariant.

Real-deployment caveat
----------------------
All geometry here assumes a roughly front-facing 2D view. Camera tilt,
perspective foreshortening and lighting all change the measured angles. A
production system would need per-camera calibration and/or MediaPipe's 3D
world landmarks; this prototype documents those spots rather than solving them.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

# NOTE: cv2 and mediapipe are imported lazily inside `Tracker` (the only place
# they are needed). This keeps the geometry helpers, landmark constants and the
# `Landmarks` accessor importable - and the rep engine unit-testable - on a
# Python where MediaPipe is not installed.

# Sources used throughout the app to say which MediaPipe solution a landmark
# belongs to. Kept as plain strings so config files need not import mediapipe.
SOURCE_POSE = "pose"
SOURCE_HANDS = "hands"

# A landmark accessor returns (x_pixels, y_pixels, visibility).
Point = Tuple[float, float, float]


# --------------------------------------------------------------------------- #
# Geometry helpers (pure functions, easy to unit-test without a camera).
# --------------------------------------------------------------------------- #
def joint_angle(a: Tuple[float, float],
                b: Tuple[float, float],
                c: Tuple[float, float]) -> float:
    """Return the angle at vertex ``b`` formed by points ``a`` and ``c``.

    Args:
        a, b, c: (x, y) points. ``b`` is the joint (vertex).

    Returns:
        The interior angle in degrees, in the range [0, 180].
    """
    radians = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
    angle = abs(math.degrees(radians))
    if angle > 180.0:
        angle = 360.0 - angle
    return angle


def euclidean(p: Tuple[float, float], q: Tuple[float, float]) -> float:
    """Return the straight-line distance between two (x, y) points."""
    return math.hypot(p[0] - q[0], p[1] - q[1])


# --------------------------------------------------------------------------- #
# Uniform landmark access.
# --------------------------------------------------------------------------- #
class Landmarks:
    """Read-only view over one frame's MediaPipe results.

    Wraps the raw Pose and Hands result objects and exposes a single
    ``get(source, index)`` method that returns pixel-space coordinates, so the
    exercise engine stays agnostic to which solution produced a landmark.
    """

    def __init__(self, pose_result, hand_result, width: int, height: int):
        self._pose = pose_result
        self._hand = hand_result
        self.width = width
        self.height = height

    def get(self, source: str, index: int) -> Optional[Point]:
        """Return ``(x_px, y_px, visibility)`` for a landmark, or ``None``.

        ``None`` means the landmark is unavailable for this frame (the relevant
        body part or hand was not detected). Callers must treat ``None`` as
        "cannot measure" rather than guessing.

        For Hands, MediaPipe does not provide a per-landmark visibility score,
        so a detected hand landmark reports visibility ``1.0`` and an absent
        hand reports ``None``.
        """
        if source == SOURCE_POSE:
            if not self._pose or not self._pose.pose_landmarks:
                return None
            lm = self._pose.pose_landmarks.landmark[index]
            return (lm.x * self.width, lm.y * self.height, lm.visibility)

        if source == SOURCE_HANDS:
            if not self._hand or not self._hand.multi_hand_landmarks:
                return None
            lm = self._hand.multi_hand_landmarks[0].landmark[index]
            return (lm.x * self.width, lm.y * self.height, 1.0)

        raise ValueError(f"Unknown landmark source: {source!r}")

    @property
    def has_pose(self) -> bool:
        return bool(self._pose and self._pose.pose_landmarks)

    @property
    def has_hand(self) -> bool:
        return bool(self._hand and self._hand.multi_hand_landmarks)


# --------------------------------------------------------------------------- #
# Tracker: owns the MediaPipe graph instances.
# --------------------------------------------------------------------------- #
class Tracker:
    """Runs MediaPipe Pose and Hands on incoming frames.

    Both solutions are always run so the user can switch between pose-based and
    hand-based exercises without re-initializing the graph (graph setup is the
    expensive part). For a battery-sensitive deployment you would lazily enable
    only the solution the active exercise needs.
    """

    def __init__(self,
                 detection_confidence: float = 0.5,
                 tracking_confidence: float = 0.5,
                 max_hands: int = 1):
        import cv2  # noqa: F401  (validated here so failure is reported early)
        import mediapipe as mp

        self._cv2 = cv2
        self._mp = mp
        self._mp_pose = mp.solutions.pose
        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

        # min_detection_confidence / min_tracking_confidence gate how sure
        # MediaPipe must be before reporting a landmark; raising them reduces
        # jitter in poor lighting at the cost of dropping frames.
        self.pose = self._mp_pose.Pose(
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            model_complexity=1,
        )
        self.hands = self._mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def process(self, frame_bgr) -> Landmarks:
        """Process one BGR frame and return a :class:`Landmarks` view."""
        cv2 = self._cv2
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Marking the buffer non-writeable lets MediaPipe avoid a copy.
        rgb.flags.writeable = False
        pose_result = self.pose.process(rgb)
        hand_result = self.hands.process(rgb)
        return Landmarks(pose_result, hand_result, width, height)

    def draw(self, image_bgr, landmarks: "Landmarks") -> None:
        """Draw the detected pose/hand skeletons onto ``image_bgr`` in place."""
        if landmarks.has_pose:
            self._mp_drawing.draw_landmarks(
                image_bgr,
                landmarks._pose.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self._mp_styles.get_default_pose_landmarks_style(),
            )
        if landmarks.has_hand:
            for hand in landmarks._hand.multi_hand_landmarks:
                self._mp_drawing.draw_landmarks(
                    image_bgr,
                    hand,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_styles.get_default_hand_landmarks_style(),
                    self._mp_styles.get_default_hand_connections_style(),
                )

    def close(self) -> None:
        """Release the MediaPipe graphs."""
        self.pose.close()
        self.hands.close()
