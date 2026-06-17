# Hand Rehab Coach (prototype)

A webcam-based coaching prototype for upper-limb and hand rehabilitation
exercises. It tracks your arm and hand with [MediaPipe](https://developers.google.com/mediapipe),
counts repetitions, checks form using **transparent geometric rules**, gives
real-time visual and spoken feedback, and stores each session so you can see
progress over time.

> ⚠️ **Disclaimer — read this first.**
> This is a **prototype for demonstration only**. It is **not a medical
> device**, it does **not** diagnose or treat anything, and it is **not a
> substitute for assessment or treatment by a licensed physical or
> occupational therapist**. Do not use it to make medical decisions. Stop any
> exercise that causes pain.

---

## What it does (and what it deliberately does not)

**It does:**

- Track pose and hand landmarks from your webcam.
- Reduce each frame to **one measured number** per exercise — a joint **angle**
  (degrees) or a normalized **distance ratio**.
- Count a repetition only when that number moves from a "relaxed" zone to a
  "contracted" zone, and judge the rep as *good* only if it met explicit
  range-of-motion and stability thresholds.
- Speak and display feedback for every rep, with a live range-of-motion bar and
  a target indicator that turns green when you reach full range.
- Save each session to a local SQLite database and print your history on quit.

**It deliberately does not:**

- Estimate body fat, body composition, calories, or anything else a camera
  cannot actually measure.
- Imply "spot reduction" or make any medical/diagnostic claim.
- Use any opaque "quality score" model. **Every** judgment (rep counted, form
  flagged) is traceable to a specific measured angle or distance crossing a
  named threshold you can read and tune in `exercises.py`.

---

## Project layout

| File | Responsibility |
|------|----------------|
| `pose_tracker.py` | MediaPipe Pose + Hands wrapper and geometry helpers (`joint_angle`, `euclidean`). |
| `exercises.py` | Exercise definitions **as data** plus the rule-based rep/form engine. All tunable thresholds live at the top as named constants. |
| `feedback.py` | On-screen overlay (HUD, ROM bar, disclaimer) and non-blocking text-to-speech. |
| `database.py` | SQLite session storage and readable history. |
| `main.py` | The app loop, camera handling, and keyboard UI. |

The `step1.py … step6.py` files are earlier exploratory prototypes kept for
reference; the modular app above supersedes them.

---

## Setup (requires Python 3.11)

MediaPipe currently provides wheels for Python 3.9–3.11 only, so use 3.11. The
recommended way is a dedicated conda environment:

```bash
# 1. Create and activate a Python 3.11 environment
conda create -n handrehab python=3.11 -y
conda activate handrehab

# 2. Install dependencies
pip install -r requirements.txt
```

On macOS you may be prompted to grant **camera** and **microphone/automation**
permissions the first time you run it (System Settings → Privacy & Security).
Spoken feedback uses the built-in macOS `say` command; on other operating
systems speech is silently disabled and everything else still works.

---

## Running

```bash
python main.py
```

### Controls

| Key | Action |
|-----|--------|
| `1` | Elbow flexion / extension |
| `2` | Shoulder abduction |
| `3` | Finger pinch (open/close) |
| `r` | Reset the current exercise's counts |
| `m` | Mute / unmute spoken feedback |
| `q` or `Esc` | Quit (saves the session and prints history) |

The HUD shows the current exercise, good/total reps, the live feedback message,
the live measured angle/value, and a range-of-motion bar. If a required body
part isn't fully in view, a warning appears and **no reps are counted** rather
than producing garbage.

---

## Adding a new exercise (config only)

Adding an exercise requires **only a new config entry** — no engine changes.

1. Open `exercises.py`.
2. (Optional) Add named threshold constants in the **TUNABLE THRESHOLDS** block
   at the top, with a comment explaining what each represents.
3. Append one `Exercise(...)` to the `EXERCISES` list. For example, a wrist
   flexion exercise measured as the elbow–wrist–index-knuckle angle:

```python
Exercise(
    key="4",
    name="Wrist Flexion",
    body_part="hand and forearm",
    measurement=Measurement(
        kind=KIND_ANGLE,
        source=SOURCE_POSE,            # or SOURCE_HANDS for hand landmarks
        points=(L_ELBOW, L_WRIST, INDEX_MCP),
    ),
    relaxed_value=170.0,               # straight wrist (rep start)
    contracted_value=120.0,            # flexed wrist (rep end -> count)
    rom_active_target=130.0,           # must flex at least this far
    rom_relaxed_target=160.0,          # must return at least this far
    unit="deg",
    active_cue="Bend your wrist further",
    relaxed_cue="Straighten your wrist",
    instruction="Rest your forearm on a table and bend the wrist.",
    form_rules=(),                     # add FormRule(...) entries to enforce stability
)
```

Pick the right `kind`:

- `KIND_ANGLE` — three landmarks `(a, vertex, c)`; value is the angle at the
  vertex in degrees.
- `KIND_DISTANCE_RATIO` — two endpoints plus `normalize_by` (two landmarks
  defining a body segment used to normalize the distance, making it
  scale-invariant to camera distance).

A `FormRule` is also pure geometry: it tracks how far one landmark drifts
relative to a reference over a rep and flags the rep if that movement exceeds
`max_range`. Every flag is therefore explainable.

---

## Tuning

All thresholds are starting points and **will need tuning per user and per
camera**. They are defined as named constants at the top of `exercises.py` (for
example `ELBOW_ROM_FLEX_TARGET`, `PINCH_RELAXED_RATIO`, `MIN_VISIBILITY`) with
comments. Adjust those rather than editing logic.

---

## Known limitations (honest notes for a real deployment)

- **Camera angle & perspective.** Geometry assumes a roughly front-/side-on 2D
  view. Tilt and foreshortening change measured angles; a production system
  would need per-camera calibration or MediaPipe 3D world landmarks. These
  spots are flagged in the code comments.
- **Lighting.** Low light reduces landmark confidence; the app refuses to
  measure low-confidence landmarks (`MIN_VISIBILITY`) rather than guess.
- **Single side / single hand.** The shipped exercises track the left arm and a
  single hand for clarity; mirroring and side selection would be added for real
  use.
- **2D only.** Distances are normalized to stay scale-invariant, but true 3D
  range of motion is not measured.
