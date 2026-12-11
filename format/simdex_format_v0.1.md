# SiMDex format v0.1: hand trajectories

SiMDex compares hands by motion, not by embodiment. Every source, human or
robot, is reduced to the same thing: per frame, the pose of each wrist and the
positions of five fingertips. This file defines how to store that, one file per
episode. The SiMDex tools compute everything else from it (wrist-local
fingertips, 30-step windows, retrieval features), so a converter only has to
produce these arrays.

## File

One episode per file, with a name ending in `.simdex.npz` (we name files after
the episode id; an id with `/` gives sub-folders), written with `numpy.savez` or
`numpy.savez_compressed`. No pickled objects: every array must load with
`numpy.load(path, allow_pickle=False)`.

| Key | Shape | Type | Content |
|---|---|---|---|
| `wrist_pos` | (T, 2, 3) | float32 | Wrist position in meters. Hand order is [left, right]. One fixed frame for the whole episode, for example the robot base. |
| `wrist_rot` | (T, 2, 3, 3) | float32 | Wrist orientation as a rotation matrix whose columns are the wrist x, y and z axes, expressed in that fixed frame (the canonical wrist frame below). |
| `fingertips` | (T, 2, 5, 3) | float32 | Fingertip positions in meters, in the same fixed frame. Finger order: thumb, index, middle, ring, little. |
| `valid` | (T, 2) | bool | False where a hand is absent, not tracked or not trustworthy. Values in invalid frames are ignored and may be NaN. |
| `meta_json` | () | str | A JSON object, see below. |
| `timestamps` | (T,) | float64 | Optional. Seconds, strictly increasing. Give it when frames are not evenly spaced; otherwise `fps` is used. |

`meta_json` fields:

| Field | Required | Content |
|---|---|---|
| `format` | yes | `"simdex-format/0.1"` |
| `episode_id` | yes | Unique within the source (the checker fails files that share one) |
| `task` | yes | One sentence describing the episode, for example `"pour water into the cup"` |
| `fps` | yes, unless `timestamps` is given | Frame rate |
| `source` | recommended | Dataset name |
| `embodiment` | recommended | Hand model, or `"human"` |
| `segments` | optional | Sub-task instructions: a list of `{"start": int, "end": int, "text": str}` with frame indices, `end` exclusive, not overlapping. When a frame is inside a segment, its text is the language for that frame; otherwise `task` is used. |
| `video` | optional | Path to a video of the episode, absolute or relative to the file. Frame i of the arrays must be frame i of the video (same frame rate and start). Used for Stage III and the side-by-side views |
| `license` | optional | Licence of the source data |

## Canonical wrist frame

Wrist-local fingertip positions are only comparable across hands if every
source uses the same wrist axes. Both hands use:

- origin at the wrist;
- **+x** from the wrist toward the base of the middle finger;
- **+z** out of the palm (the palm normal, on the palm side);
- **+y = z × x**.

Consequences, which `simdex_check.py` uses as sanity checks: for an open hand,
every fingertip has x > 0 in the wrist frame; the right thumb tip has y < 0 and
the left thumb tip has y > 0. In every pose, open or closed, the index fingertip
lies on the thumb side of the little fingertip: smaller y for the right hand,
larger y for the left hand (the checker tests this one, because the thumb tip
crosses the midline in pinches and grasps). If a hand model defines its wrist
link with other axes, multiply by one fixed rotation per hand so that it
matches this frame.

With a URDF whose zero pose is an open hand, the rotation can be estimated from
the model: x from the wrist toward the middle fingertip, y across the
fingertips (index to little for the right hand, little to index for the left),
made orthogonal to x, and z = x × y. Bending a finger must then move its tip
toward +z; if it does not, the model is the other side's hand. The generic
converter below does this (`--suggest-axes` prints it).

## Requirements and limits

- Units are meters and seconds; rotations are proper rotation matrices
  (orthonormal, determinant +1).
- Any frame rate from 10 to 240 fps is accepted; the tools resample to 30 fps.
  A sample covers the current frame and 30 future steps (about 1 s), so an
  episode needs more than 1 s of valid frames to give any sample.
- Both hands are expected, because the method is bimanual. Single-hand data is
  accepted (mark the other hand invalid); the missing hand is then left out of
  scoring.
- Five fingertips per hand are required. Hands with fewer fingers are not
  supported in v0.1.

## What the tools compute from it

Following Sec. 3.1 and App. A of the paper: the wrist-local fingertip
configuration `p_t = R_tᵀ (q_t − o_t)` (15 values per hand); for each future
step k = 1..30, the wrist action (translation `R_tᵀ (o_{t+k} − o_t)` and the
axis-angle of `R_tᵀ R_{t+k}`) and the fingertip target `p_{t+k}`; the 42
shared dimensions (2 × 6 wrist + 2 × 15 fingertips); and the features of
Stage I (Recall) and Stage II (Ranking).

## Converting data

With the package installed (`pip install pysimdex`), `simdex convert SOURCE` runs the converters
(`python -m simdex.sources.SOURCE` does the same).

- EgoDex: `simdex convert egodex --split test`.
- SharpaDex v1.0: `simdex convert sharpadex`.
- Any LeRobot dataset (layout v2.x or v3.0) of a robot with a URDF:
  `simdex convert lerobot --dataset DIR --spec SPEC.json --out DIR`. A small
  JSON spec maps data columns to URDF joints (with an optional scale and offset,
  e.g. for hands recorded as 0–1 closure), names the wrist and fingertip links,
  or a column holding the wrist pose, and gives the fixed rotation of each wrist
  or `"auto"`. The specs for SharpaDex, Humanoid Everyday (Unitree H1-2 with
  Inspire hands) and Unitree's G1 datasets (Inspire or BrainCo hands) in
  `configs/lerobot/` are worked examples; the module's docstring describes every
  field.
- Anything else: give `prompts/convert_to_simdex.md` to your AI coding
  assistant together with your data, your robot description and
  `tools/simdex_check.py`.

## Check a file

```
python tools/simdex_check.py path/to/file_or_folder
```

(`simdex check` is the same; the file in `tools/` needs only NumPy, so it can be handed out alone.)

It prints PASS or FAIL per file. Errors mean the file cannot be used. Warnings
mean it can be used but something looks wrong; a wrong unit, axis or hand order
is the usual cause. Notes are for information (single-hand data, a missing
video, a task given as an identifier rather than a sentence).

The checker cannot see every mistake. If the finger joints of the two hands are
swapped while the wrists are right, for example, each hand still looks like a
valid hand. Look at the result once: draw the fingertips on the video, or check
that the hand an instruction names is the one whose fingers move.
