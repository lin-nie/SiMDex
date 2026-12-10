# Prompt: convert your hand data to SiMDex format

Copy everything below the line into your AI coding assistant, and give it access
to your data, your robot description (URDF or MJCF) if you have joint angles,
and `tools/simdex_check.py` from the SiMDex repository. It will write a small
converter, run it and check the result. Your data stays on your machine.

---

Please convert my hand-motion data into **SiMDex format v0.1**, so that it can
be searched against large human egocentric datasets.

**What I give you:** my data (a folder or one example episode) and any
documentation I have. If the data stores joint angles, also the robot
description (URDF or MJCF) of the arms and hands.

**Target: one file per episode, `<episode_id>.simdex.npz`,** written with
`numpy.savez`, with no pickled objects:

| Key | Shape | Type | Content |
|---|---|---|---|
| `wrist_pos` | (T, 2, 3) | float32 | Wrist position in meters; hand order [left, right]; one fixed frame for the whole episode (for example the robot base) |
| `wrist_rot` | (T, 2, 3, 3) | float32 | Wrist orientation: a rotation matrix whose columns are the wrist x, y, z axes in that fixed frame |
| `fingertips` | (T, 2, 5, 3) | float32 | Fingertip positions in meters, same fixed frame; order thumb, index, middle, ring, little |
| `valid` | (T, 2) | bool | False where a hand is missing, not tracked or not trustworthy |
| `meta_json` | () | str | JSON string with `"format": "simdex-format/0.1"`, `"episode_id"`, `"task"` (one sentence describing the episode), `"fps"`, `"source"`, `"embodiment"`; optional `"segments"`: a list of `{"start", "end", "text"}` (frame indices, end exclusive) for sub-task instructions; optional `"video"`: path to the episode video, whose frame i is frame i of the arrays |

**Wrist frame, the same for both hands:** origin at the wrist; +x from the wrist
toward the base of the middle finger; +z out of the palm; +y = z × x. For an
open hand, every fingertip then has x > 0, the right thumb tip has y < 0 and the
left thumb tip has y > 0; in any pose, the index fingertip has a smaller y than
the little fingertip for the right hand and a larger y for the left hand. If my
hand model uses other axes, use one fixed rotation per hand to match this frame.

**Steps**

1. Look at my data. List the fields you find and the ones you will use. Ask me
   only when something essential is missing, for example the URDF or which hand
   is left. Documentation can be wrong: check the order of the hands and joints
   on the data itself. For an episode whose description names one hand, that
   hand's fingers should move; drawing on the video settles it.
2. If the data has joint angles, compute wrist poses and fingertip positions by
   forward kinematics. Use the link at the tip (or pad) of each finger; if the
   URDF has none, use another description of the same hand that has them, or
   add the offset from the last finger joint to the fingertip. If hand joints
   are stored in other units (for example 0 to 1 for open to closed), map them
   to the URDF's joint angles and tell me how. If the hand has fewer than five
   fingers, stop and tell me: version 0.1 needs five.
3. Find the fixed rotation, per hand, from my wrist link axes to the wrist frame
   above.
4. Write `convert_to_simdex.py`: input path in, one `.simdex.npz` per episode
   out. Never modify my original files. Do not invent data or interpolate across
   long gaps; mark those frames invalid instead. For `task`, use the most
   specific description each episode has, and check that episodes of different
   tasks get different texts (copied metadata fields happen).
5. Run `python simdex_check.py <output folder>` and fix problems until every
   file passes. Warnings about the wrist frame or the index/little fingertip
   order usually mean that an axis or the hand order is wrong.
6. For one episode, plot the five fingertips in the wrist frame over time, or
   draw them on the video, so I can see that the motion looks right.
7. Tell me in a few lines: the fields you used, the fixed rotations, your
   assumptions, and how many frames you marked invalid.

Keep my data on my machine; do not upload it anywhere.
