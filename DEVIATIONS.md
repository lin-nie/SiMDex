# How this implementation differs from the paper

This repository is an independent implementation based on Sec. 3 and App. A–B of *SiMDex: Mining
Similar Egocentric Videos for Cross-Embodiment Dexterous Manipulation*
([arXiv 2608.04196](https://arxiv.org/abs/2608.04196)); differences are listed in this file. It is not
the code that produced the paper's results.

It keeps the paper's skeleton: one hand description shared by humans and robots (each hand's wrist
pose and five fingertips, now and over the next 30 frames) and three stages (recall, ranking, check).
The defaults are ours. This file says in plain words what we changed, why, and how to get the paper's
setting back; then which details the paper leaves open and what we chose for them. The labels D1,
D2, ... are the ones used in code comments.

## The paper's settings

| What | Command line | Python |
|---|---|---|
| Stage I's 10,000 candidates and Stage II as in the paper (D16, D17, D18) | `--paper` on `simdex search`, `simdex demo`, `simdex app`, `simdex mine`, `simdex selfcheck` | `RetrievalConfig.paper()` |
| Mirroring as in the paper (D5) | `simdex pool --paper`, then use the new pool | `PoolConfig(mirror_language=False)` |
| Robot clips neither speed-filtered nor smoothed (D19) | `--paper` on `simdex search`, `simdex demo`, `simdex app`, `simdex mine` | `AnchorConfig.paper()` |

**Same as the paper:** the hand description (per step, 42 numbers: for each hand the wrist motion,
6, and the fingertips in the wrist frame, 15), 30 steps ahead at 30 fps; the preprocessing steps of
the human pool in the paper's order; Stage I (distance between the normalized wrist-local fingertips,
MiniLM language similarity, reciprocal-rank fusion 0.5/(60 + rank) + 0.5/(60 + rank), 10,000
candidates in pools of up to 635,756 clips, D18); Stage II's rank sum, the best clip per human episode and 100 results per robot clip; the
union over robot clips; Stage III only as a check (it never changes which human clips are retrieved).

## Changes from the paper

### D16. Each hand counts by how much it moves, and a new part compares how much each hand moves

- **Paper.** Stage II has four parts: wrist path, fingertip paths, and the speed profiles of wrist
  translation and rotation. Each is computed per hand and the two hands are added with equal weight.
- **Here.** In the wrist-path and speed-profile parts, each hand is weighted by how far its wrist
  moves in the robot clip (its one-second path plus 5 mm), the two weights adding up to the number of
  hands. A fifth part, *amount of motion*, compares how far each hand moves in the candidate and in
  the robot clip. Fingertip paths are added with equal weight, as in the paper.
- **Why.** These parts are cosine similarities, so they ignore size: a hand resting on the table still
  shows a few millimetres of tracking jitter, and its cosine counted as much as the working hand's.
  With the paper's setting, in 36% of the top 10 results for a robot clip the same hands were moving
  and resting as in the robot clip; with this change, in 66%. The matched hands' amounts of motion
  also came closer (typically 2.6 times larger or smaller before, 1.7 times after). Both settings pass
  our human-to-human check: a human clip used as the query always finds its own episode first.
- **Paper setting.** `--paper`, or `RetrievalConfig.paper()`.

### D17. Language is also ranked in Stage II

- **Paper.** The instruction text is used in Stage I only, fused with the hand pose; Stage II ranks by
  motion alone.
- **Here.** The Stage I language similarity is also one of the Stage II parts, with the same weight as
  each motion part.
- **Why.** Stage I passes 10,000 candidates on, and among them the motion ranks alone decided the
  order: the median language similarity of a robot clip's top 10 was 0.26. With this part it is 0.44,
  for a small loss in hand agreement (66% → 62% in the measure of D16). Side-by-side figures of
  randomly drawn robot clips showed more of the same objects and actions, for example cups for cup
  tasks.
- **Paper setting.** `--paper` (which also undoes D16). To drop only this part:
  `RetrievalConfig(components=("wr", "ft", "tr", "rot", "amt"))`.

### D18. In large pools, Stage I passes more candidates on

- **Paper.** Stage I passes 10,000 candidates to Stage II.
- **Here.** 10,000 in pools of up to 635,756 clips (the EgoDex test split; the demo's pool is
  smaller), and the same share, 1.57%, of a larger pool: 1,075,252 candidates for all of EgoDex
  (68.4 million clips). Stage II ranks them all.
- **Why.** All of EgoDex has 3,464 different instructions for its 68 million clips, so thousands of
  clips share the instruction closest to the robot's (a median of 7,858 for our 22 robot examples, up
  to 148,166). Tied clips share the best language rank (D7), and they filled nearly all of the 10,000
  places whatever their hand pose: clips that move more alike never reached Stage II. With 1.57%, on
  the same 22 robot clips at 95 moments, the top result's wrist path agreed better (cosine summed over
  the hands, 1.10 → 1.26 of 2), its amount of motion came much closer (−1.43 → −0.83; 0 is equal),
  its fingertip paths and speed profiles a little closer, and its language similarity fell a little
  (0.57 → 0.52). Pools up to the test split's size are not affected.
- **Speed.** Stage I measures the pose distance to every clip in blocks on up to 16 CPU threads and
  then ranks only the clips that can still reach its top K_I; Stage II scores its candidates in
  blocks on the same threads. The results are exactly those of ranking every clip one by one, with any
  number of threads. On a 36-core server, a search of all of EgoDex takes about 4 s once the pool is
  open and in memory (41 GB).
- **Paper setting.** `--paper` (which also undoes D16 and D17); `RetrievalConfig(k1_fraction=0)` for
  this change alone; `simdex mine --k1 N` for exactly N candidates.

### D5. Mirrored human episodes also swap "left" and "right" in their instructions

- **Paper.** Each human episode is mirrored left–right at random, replacing the original.
- **Here.** The same, and in a mirrored episode the words "left" and "right" in the instructions are
  swapped too. The coin for each episode comes from a hash of its name (seed 0), so it does not
  depend on the order of processing.
- **Why.** About 10% of EgoDex instructions name a hand ("with the right hand"). Without the swap, a
  mirrored episode's text names one hand while its motion uses the other.
- **Paper setting.** `simdex pool --paper` (it builds a new pool), or `PoolConfig(mirror_language=False)`.

### D19. Robot clips are filtered and smoothed like human ones

- **Paper.** The wrist-speed filter and the smoothing are steps of the EgoDex preprocessing (Sec. 3.1,
  App. B.1). Robot data is recovered by forward kinematics and then goes through the same description
  and slicing as the human data, without these two steps.
- **Here.** Robot clips, and uploaded ones, get the same wrist-speed filter (D3) and smoothing (D4) as
  the human pool. They are never mirrored.
- **Why.** Both sides are then compared after the same filtering. On SharpaDex the speed filter removes
  no frame. The smoothing moves fingertip paths little but reorders close candidates: for 40 random
  SharpaDex clips on the EgoDex test split, it moves a clip's fingertip paths by 0.4 mm at the median
  (1.9 mm at most), and leaving it out changes the first result for 17 of the 40 clips with our
  settings and for 24 with the paper's.
- **Paper setting.** `--paper` (which also undoes D16, D17 and D18); `AnchorConfig.paper()` for this
  change alone.

### Additions that leave the paper's cases unchanged

- **D11. Other frame rates.** Data not recorded at 30 fps is resampled to 30 fps (positions linearly,
  rotations by slerp). EgoDex and SharpaDex are both 30 fps, so this only matters for your own data.
- **D12. One hand.** A robot clip, or an uploaded one, with only one valid hand is accepted, and only
  that hand is scored. Human clips still need both hands, as in the paper.
- **Default frame.** When no frame is given, `simdex search` and the demo page start at a clip where
  the hands clearly move, inside the episode's longest sub-task and away from its start and end.
  Mining uses every frame (D8).

## Details the paper leaves open

- **D1. Wrist axes.** The paper writes the fingertips in the wrist frame but does not say how the
  wrist axes point, and every data source has its own. We use one rule for all hands (x from the
  wrist toward the middle-finger knuckle, z out of the palm; `format/simdex_format_v0.1.md`) and give
  each source one fixed rotation per hand: for EgoDex estimated once from the knuckle positions
  (`scripts/estimate_wrist_frames.py`), for SharpaDex read from the dataset's TCP axes and checked
  against the hand model, for other robots estimated from the hand model at its zero pose
  (`simdex convert lerobot --suggest-axes`). Check: for an open, flat human hand and the robot hand at
  its zero pose, the normalized fingertip positions have a cosine of 0.968.
- **D2. Body frame.** The paper expresses human hands in a body-centred frame to remove head motion.
  EgoDex poses are already in a fixed world frame, so head motion never enters them. We use one fixed
  frame per episode at the median hip position (z up, x forward, y to the left, like the robot base).
  The description, which is in the wrist frame, does not change with it; it gives gravity-aligned
  axes for plots. `body_frame: world` keeps EgoDex's own frame.
- **D3, D15. Which human frames count.** A hand's frame counts when its tracking confidence is at least
  0.5 and its wrist moves no faster than 2.5 m/s; a human clip needs both hands on all 31 frames. This
  also stands in for the paper's quality filter, whose thresholds are not given. On the EgoDex test
  split, 6.5% of hand-frames have a confidence below 0.5, and the speed cap only removes tracking
  jumps (99.99% of wrist speeds are below 1.7 m/s). Episodes without confidences are kept. Options:
  `simdex convert egodex --min-hand-conf`, `simdex pool --max-wrist-speed`. The last 30 frames of an
  episode start no clip, as their next 30 frames are not all there; the paper masks steps past the
  end of an episode, which suggests that it may keep such clips, but it does not say.
- **D4. Smoothing.** Savitzky–Golay, 9 frames, order 2, within each run of valid frames (never across
  a gap), for wrist and fingertip positions and the wrist rotations (made orthonormal again
  afterwards). On the EgoDex test split it moves the wrist by 0.1 mm at the median (2.8 mm at the 99th
  percentile) and keeps the peaks of fast motions better than a moving average.
- **D6. Speed profiles.** The paper's operator turns 30 per-step speeds into 10 numbers. For rotation
  we use the angle actually turned in each step (not the difference of rotation vectors, which also
  depends on how far the hand has already turned). The 30 speeds are scaled to unit length, and the 10
  numbers are read at the middles of 10 equal parts of the path. A hand that does not move gives a
  zero profile, whose similarity is 0.
- **D7. Ties.** Many human episodes share one instruction, so language ranks often tie. Tied clips
  share a rank (1 + the number of clips strictly better); remaining ties are broken by the pose rank,
  then by the clip's index, so that results are reproducible. Stage II ranks each part the same way
  and orders clips with the same rank sum by their Stage I rank, then by index.
- **D8. Which robot frames are searched.** For mining, every frame whose next 30 frames have a valid
  hand (`--stride` keeps every n-th). Each frame is searched on its own; the result is the union, each
  human clip once.
- **D9. SharpaDex wrist.** The wrist pose is the dataset's `tcp_pose`. Its link is not in the public
  hand model; we take it to be the hand's root link, 29.5 mm in front of the flange, and compute the
  fingertips from there with the hand model. Drawn into the dataset's cameras, the fingertips then
  land on the fingers; from the flange they would overshoot by about 3 cm
  (`scripts/check_tcp_origin.py`).
- **D10. SharpaDex instructions.** Each frame takes the text of its sub-task without the trailing
  "| Skill: …" tag; frames outside every sub-task (11%) take the Instruction part of the task text.
- **D13. Stage III.** The paper describes an optical-flow check of where the motion is, which way it
  goes and how its amount changes, with fixed weights that slightly favour place and direction. We use
  Farnebäck flow on frames 160 px wide and subtract each frame's median flow (most of the head's own
  motion). Per frame we keep the amount of motion in each cell of a 4 × 4 grid, a histogram of 8
  directions and the overall amount; a clip adds them up over its 30 steps. The score is 0.4 × place +
  0.4 × direction + 0.2 × amount over time (cosines). The human side is computed once per pool, so
  the check costs about 0.4 s per robot clip on a CPU. Robot clips without a video skip Stage III.
- **D14. Reversible EgoDex tasks.** Some episodes carry two descriptions (for example adding and
  removing a lid). When the file says which one applies (`which_llm_description`, in EgoDex files
  released from July 2025), we use it; otherwise a candidate's language similarity is the larger of
  the two.
