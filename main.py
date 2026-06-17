"""main.py

Entry point for the hand-rehabilitation coaching prototype.

Wires the modules together:
  webcam (OpenCV) -> Tracker (MediaPipe) -> ExerciseSession (rules/counting)
  -> feedback (overlay + speech) -> Database (persistence on quit/switch).

Controls
--------
  1 / 2 / 3   switch exercise (see the on-screen key hint)
  r           reset the current exercise's counters
  m           mute / unmute spoken feedback
  q  or  Esc  quit (saves the current session and prints history)

This is a PROTOTYPE for demonstration. It is not a medical device and is not a
substitute for assessment or treatment by a licensed therapist.
"""

from __future__ import annotations

import cv2

from database import Database
from exercises import EXERCISES, ExerciseSession, exercise_by_key
from feedback import Speaker, draw_overlay
from pose_tracker import Tracker

WINDOW = "Hand Rehab Coach (prototype)"
CAM_INDEX = 0
# Request a known frame size; the actual size is read back from each frame so
# overlay math stays correct even if the camera ignores the request.
REQUEST_W, REQUEST_H = 960, 720


def _keymap_hint() -> str:
    keys = "  ".join(f"{ex.key}:{ex.name.split()[0]}" for ex in EXERCISES)
    return f"keys  {keys}   r:reset  m:mute  q:quit"


def main() -> None:
    db = Database()
    speaker = Speaker(enabled=True)
    tracker = Tracker(detection_confidence=0.5, tracking_confidence=0.5)

    # One live session object per exercise, so switching back and forth keeps
    # each exercise's running counts until it is explicitly reset or saved.
    sessions = {ex.key: ExerciseSession(ex) for ex in EXERCISES}
    current_key = EXERCISES[0].key

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUEST_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUEST_H)
    if not cap.isOpened():
        print("ERROR: could not open the webcam (camera index "
              f"{CAM_INDEX}). Close other apps using the camera and retry.")
        return

    keymap = _keymap_hint()
    flash_frames = 0  # brief green flash on a good rep

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                # Transient read failures shouldn't crash the loop; skip frame.
                continue

            # Mirror the frame so movements feel natural (like a mirror). Note:
            # this does not affect the geometry, which is symmetric, but a real
            # deployment tracking a *specific* limb would account for the flip.
            frame = cv2.flip(frame, 1)

            session = sessions[current_key]
            ex = session.ex

            # MediaPipe inference can occasionally raise on malformed frames;
            # guard it so one bad frame never takes the app down.
            try:
                landmarks = tracker.process(frame)
                update = session.update(landmarks)
                tracker.draw(frame, landmarks)
            except Exception as exc:  # noqa: BLE001 - last-resort robustness guard
                print(f"warning: skipped a frame due to: {exc}")
                update = None

            if update is not None:
                if update.rep_counted:
                    speaker.speak(update.speak)
                    if update.rep_good:
                        flash_frames = 8

                draw_overlay(
                    frame,
                    exercise_name=ex.name,
                    instruction=ex.instruction,
                    good_reps=session.good_reps,
                    total_reps=session.total_reps,
                    feedback=update.message,
                    value=update.value,
                    unit=ex.unit,
                    progress=update.progress,
                    visible=update.visible,
                    rep_good_flash=flash_frames > 0,
                    keymap_hint=keymap,
                )

            flash_frames = max(0, flash_frames - 1)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(5) & 0xFF
            if key in (ord("q"), 27):  # q or Esc
                break
            elif key == ord("r"):
                session.reset()
                speaker.speak(f"{ex.name} reset")
            elif key == ord("m"):
                speaker.enabled = not speaker.enabled
            else:
                target = exercise_by_key(chr(key)) if 32 <= key < 127 else None
                if target is not None and target.key != current_key:
                    # Save the session we're leaving (if it has reps) so progress
                    # is never lost on a switch, then make the new one active.
                    db.save_session(ex.name, session.total_reps, session.good_reps)
                    sessions[current_key].reset()
                    current_key = target.key
                    speaker.speak(f"Switched to {target.name}")
    finally:
        # Persist whatever the user was doing when they quit.
        final = sessions[current_key]
        db.save_session(final.ex.name, final.total_reps, final.good_reps)

        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        speaker.close()

        print(db.format_history())
        db.close()


if __name__ == "__main__":
    main()
