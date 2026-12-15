<div align="center">

# SiMDex retrieval

**Find human hand motions that match a robot clip.**

[![arXiv](https://img.shields.io/badge/arXiv-2608.04196-b31b1b.svg)](https://arxiv.org/abs/2608.04196)
[![Project page](https://img.shields.io/badge/project-page-1f6feb.svg)](https://lin-nie.github.io/SiMDex/)
[![Demo on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20demo-Hugging%20Face-ffcc4d.svg)](https://huggingface.co/spaces/lin-nie/SiMDex)
[![PyPI](https://img.shields.io/pypi/v/pysimdex.svg?label=pypi%20pysimdex&color=3775a9)](https://pypi.org/project/pysimdex/)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://pypi.org/project/pysimdex/)
[![Code license](https://img.shields.io/badge/code%20license-Apache--2.0-2ea44f.svg)](https://github.com/lin-nie/SiMDex/blob/main/LICENSE)

**[Paper](https://arxiv.org/abs/2608.04196)** ·
**[Project page](https://lin-nie.github.io/SiMDex/)** ·
**[Online demo](https://huggingface.co/spaces/lin-nie/SiMDex)** ·
**[Video](https://www.youtube.com/watch?v=SsqdK0xTtzY)** ·
**[Colab](https://colab.research.google.com/github/lin-nie/SiMDex/blob/main/notebooks/try_simdex.ipynb)**

<p align="center">
  <a href="https://www.youtube.com/watch?v=SsqdK0xTtzY"><img src="https://i.ytimg.com/vi/SsqdK0xTtzY/maxresdefault.jpg" width="80%" alt="The SiMDex video on YouTube: robot and human hands at work"></a>
  <br>
  <sub>▶ The SiMDex video on YouTube, from the project page.</sub>
</p>

</div>

## News

- **2026.12** · [pysimdex 0.3.0](https://pypi.org/project/pysimdex/0.3.0/): a search of all of EgoDex in
  about 4 s once the pool is in memory, and the top clips move more alike. A
  [Colab notebook](https://colab.research.google.com/github/lin-nie/SiMDex/blob/main/notebooks/try_simdex.ipynb)
  runs the Quick start.
- **2026.12** · [pysimdex 0.2.0](https://pypi.org/project/pysimdex/0.2.0/): `pip install pysimdex`, and a
  Quick start from nothing to the human clips found for a robot clip in about 7 minutes on a CPU.
- **2026.12** · Code released, with an [online demo](https://huggingface.co/spaces/lin-nie/SiMDex) on
  Hugging Face that searches with robot clips from SharpaDex v1.0.
- **2026.08** · Paper released on [arXiv](https://arxiv.org/abs/2608.04196).

## Abstract

Egocentric videos of human hands are being collected for robot manipulation at an ever larger scale,
yet it is unclear which of them help a dexterous robot task. SiMDex treats the choice as a
recommendation problem: for each robot demonstration, it retrieves the human clips whose hands move
most like the robot's. Human and robot hands are described the same way: a clip is one second of two
hands, the wrist and the five fingertips of each hand, now and over the next 30 frames. Three stages
search a pool of egocentric human videos (EgoDex): they recall candidates by hand pose and language,
rank them by how the hands move, and check the motion in the videos with optical flow. The paper
uses the retrieved clips to post-train robot policies; this repository implements the retrieval.

<p align="center">
  <img src="https://lin-nie.github.io/SiMDex/static/images/method_hires.png" width="100%" alt="The three stages: recall by language and hand pose, ranking by wrist trajectory, wrist rotation and finger trajectory, and re-ranking with optical flow">
  <br>
  <sub>The three stages as in the paper (figure from the project page). This implementation's differences are in DEVIATIONS.md.</sub>
</p>

The code in this repository is an independent implementation based on Sec. 3 and App. A–B of
*SiMDex: Mining Similar Egocentric Videos for Cross-Embodiment Dexterous Manipulation*
([arXiv 2608.04196](https://arxiv.org/abs/2608.04196)); differences are listed in
[DEVIATIONS.md](https://github.com/lin-nie/SiMDex/blob/main/DEVIATIONS.md). It is not the code that
produced the paper's results. The defaults are our own; DEVIATIONS.md says what they change, why,
and how to switch back to the paper's setting (mostly one flag, `--paper`).

## Highlights

- **Search with a robot clip.** `simdex search` prints the three human clips whose hands move most
  like the robot's, with the rank of each part of the motion, and writes them next to the robot clip
  in a video.
- **Bring your own robot.** One command converts a LeRobot dataset with a URDF; specs come with the
  package for SharpaDex v1.0, the Unitree H1-2 of Humanoid Everyday, and the Unitree G1 with Inspire or
  BrainCo hands. For other data, a prompt asks your AI coding assistant to write the converter, and a
  one-file checker tests what it writes.
- **A page to explore.** `simdex demo` opens the search in your browser: pick another moment or
  episode, or upload your own. The page also runs [on Hugging Face](https://huggingface.co/spaces/lin-nie/SiMDex).
- **Small or large human pools.** From the demo's 177 EgoDex episodes to the whole test split (3,243
  episodes) or all of EgoDex (338,234): a search of all of EgoDex takes about 4 s on a 36-core server
  once the pool is in memory.
- **No GPU needed.** Install with pip; everything runs on a CPU.
- **The paper's setting, one flag away.** `--paper` switches back to it, and every difference is in
  [DEVIATIONS.md](https://github.com/lin-nie/SiMDex/blob/main/DEVIATIONS.md).

## Try it online

<p align="center">
  <a href="https://huggingface.co/spaces/lin-nie/SiMDex"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-lg.svg" alt="Open the demo in Hugging Face Spaces"></a>
</p>

- **Pick a robot clip** (SharpaDex v1.0). SiMDex compares how the robot's wrists and fingertips move
  over the next second with one-second clips of people's hands from EgoDex.
- **See the three that move most alike:** the clips side by side, which hand, what the person does,
  and where the motion is most alike.
- **Or upload your own robot episode** in SiMDex format. Uploaded files are processed in memory and
  not kept.

## Quick start

From nothing to the human clips found for a robot clip of
[Humanoid Everyday](https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday), on a CPU: about 7
minutes of downloading and computing with 8 cores and a fast connection. The same steps run in Colab
on its free CPU runtime (`notebooks/try_simdex.ipynb`):
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lin-nie/SiMDex/blob/main/notebooks/try_simdex.ipynb)

```bash
pip install pysimdex --extra-index-url https://download.pytorch.org/whl/cpu    # 3 min, 2.2 GB
simdex quickstart        # the human pool, and a SharpaDex example: 2 min, 1 GB (see below)
simdex convert lerobot --dataset USC-PSI-Lab/humanoid-everyday --spec humanoid_everyday_h1 \
    --episodes 3764 --out ~/simdex_demo/h1                         # one robot episode: 130 MB, 20 s
simdex search --pool ~/simdex_demo/pool ~/simdex_demo/h1/humanoid_everyday_h1/episode_003764.simdex.npz
```

What these commands do:

- `simdex quickstart` downloads 177 EgoDex episodes (0.8 GB) from Apple, one SharpaDex season (0.1 GB)
  and the sentence encoder (0.1 GB). It builds a small human pool in `~/simdex_demo/pool` and searches
  it with a SharpaDex robot clip. If you have EgoDex already, `--egodex-dir PATH` uses your copy (PATH
  holds the unzipped `test/`).
- `simdex search` needs the pool. It shows the human clips from the EgoDex videos the pool was built
  from, or draws them from the pool's data if the videos have moved.
- It picks a moment of the robot episode where the hands clearly move and lists other such moments
  (`--frame T` searches another).
- It prints the three human clips whose hands move most like the robot's, and writes them next to the
  robot clip in `simdex_result.mp4`, in the current folder.

The sections below explain each step.

## Install

```bash
python3 -m venv simdex-env && source simdex-env/bin/activate      # a new environment (optional)
pip install pysimdex --extra-index-url https://download.pytorch.org/whl/cpu
```

- Python 3.10 or newer; about 3 minutes and 2.2 GB (pip keeps another 0.5 GB in its cache), and the
  sentence encoder (0.1 GB) is downloaded on the first run.
- The package is called `pysimdex` on PyPI; it installs the `simdex` command and the Python module
  `simdex` (`import simdex`).
- Everything runs on a CPU: the extra index gives the CPU build of PyTorch (used by the sentence
  encoder), a much smaller download. Leave it out to get the GPU build.

## Demo

```bash
simdex demo
```

- The first run downloads about 0.8 GB of EgoDex from Apple (up to 20 episodes of each of ten
  test-split tasks, 177 in all, read straight out of Apple's official zip file) and about 100 MB of
  SharpaDex v1.0 from Hugging Face (one collection season).
- It converts both to the SiMDex format and builds a small human pool, all in `~/simdex_demo` (`--out`
  to change it). This takes a few minutes (2 in our test with 8 cores, 48 s of it the download).
- Then the demo page opens on `http://127.0.0.1:7860` with a Sharpa Wave hand unscrewing a bottle cap
  and the three most similar human clips, with the rank of each part of the motion.
- Pick another frame or episode there, or upload your own episode: it is checked and searched in
  memory and not kept. Later starts skip the steps already done.
- If you have downloaded EgoDex already, use your copy: `--egodex-dir PATH` (the folder that holds the
  unzipped `test/`) on `simdex demo` or `simdex quickstart`.

The same example on the command line, without the page:

```bash
simdex quickstart
```

```text
4/4  query

Format check: PASS

unscrew_bottle_cap/season_POC22048_2026_06_29_13_44_42_train/000000, frame 741 of 1155 (24.7 s; a moment where the hands clearly move): Rotate the cap counter-clockwise to unscrew it from the bottle.
Other moments where the hands clearly move: frames 216 (7.2 s), 568 (18.9 s), 895 (29.8 s), 968 (32.3 s); search one with --frame T.
CPU time: Stage I 0.01 s, Stage II 0.04 s, Stage III 0.29 s. Ranks are among the 10,000 Stage I candidates (1 = most similar).

#  human clip                   frame  mirrored  task                                              fingertips  wrist path  speed  turn speed  how far  language  flow (Stage III)
-  ---------------------------  -----  --------  ------------------------------------------------  ----------  ----------  -----  ----------  -------  --------  ----------------
1  screw_unscrew_bottle_cap/15  146    yes       Screw the cap back onto the metal water bottl...  1670        2999        883    642         808      366       0.68 (#41)
2  screw_unscrew_bottle_cap/17  1      no        Unscrew the cap from the metal water bottle p...  2310        790         185    1543        1425     1116      0.58 (#81)
3  vertical_pick_place/15       5      no        Pick up the lid vertically from the pink tabl...  58          1040        2060   1320        33       2893      0.70 (#33)

#1 screw_unscrew_bottle_cap/15, frame 146: closest in language (rank 366 of 10,000) and turn speed (rank 642 of 10,000); language similarity 0.73 (matched as its mirror image; shown mirrored)
#2 screw_unscrew_bottle_cap/17, frame 1: closest in speed (rank 185 of 10,000) and wrist path (rank 790 of 10,000); language similarity 0.69
#3 vertical_pick_place/15, frame 5: closest in how far (rank 33 of 10,000) and fingertips (rank 58 of 10,000); language similarity 0.48
```

How to read it:

- The numbers are ranks among the 10,000 Stage I candidates (1 = most similar) for each part of the
  motion.
- The rows are in Stage II order, by the sum of these ranks; "flow" is the Stage III similarity of
  the videos and its rank within the top 100, a check that does not reorder them.
- With `--paper`, "how far" and "language" show "-": they are not part of the paper's Stage II.
- The command also writes `~/simdex_demo/result.mp4`: the robot clip at the top left, the human clips
  next to it.
- With `--no-video`, only the EgoDex pose files are downloaded (0.16 GB): no Stage III, and the human
  clips are drawn instead of shown.
- This output comes from EgoDex as Apple serves it now; with an older copy (one that gives some
  episodes two descriptions) the ranks and texts can differ a little.

The demo's human pool is small: 177 episodes of ten tasks, 152 of which have one-second clips with
well-tracked hands (stack and unstack cups or bowls, pick and place food, add or remove a lid, pour,
open or close a box and put things in or out, pick up and put down a case or bag, vertical pick and
place, screw or unscrew a bottle cap, put cups into a rack or take them out). A robot clip finds close
matches when its motion is like one of these; [a larger pool](https://github.com/lin-nie/SiMDex#a-larger-human-pool)
covers more.

## How the search works

Every source is converted to one file format, the [SiMDex format](https://github.com/lin-nie/SiMDex/blob/main/format/simdex_format_v0.1.md): per
frame, the wrist pose and the five fingertip positions of each hand, with one wrist frame for every
hand (x toward the middle-finger knuckle, z out of the palm). A clip is described by the fingertips
in the wrist frame and by the wrist and fingertip paths over the next 30 frames.

- **Stage I, recall.** Distance between the normalized wrist-local fingertip poses, and similarity of
  the instructions (all-MiniLM-L6-v2), fused by reciprocal-rank fusion; 10,000 candidates, or 1.57%
  of a pool larger than the EgoDex test split.
- **Stage II, ranking.** Wrist path, fingertip paths, translation and rotation speed profiles, amount
  of motion, and language, each ranked among the candidates; the ranks are summed, the best clip of
  each human episode is kept, and the top 100 are returned.
- **Stage III, check.** An optical-flow description of each clip's video (where the motion is, which
  way it goes, how its amount changes over the second) scores the top 100 against the robot clip. It
  does not change the retrieved set.

Preprocessing, and the paper's setting:

- The human pool is preprocessed as in the paper (body-centred frame, tracking-quality and speed
  filters, smoothing, wrist-local fingertips, random left-right mirroring of whole episodes).
- Robot clips get the same speed filter and smoothing but are never mirrored; the paper applies these
  two steps to the human pool only.
- `--paper` on `simdex search`, `demo`, `app`, `mine` and `selfcheck` switches Stage II back to the
  paper's four components with equal hand weights, keeps 10,000 Stage I candidates in any pool and
  leaves robot clips unfiltered and unsmoothed, and `simdex pool --paper` mirrors episodes as the paper
  does.
- Every choice the paper leaves open and every difference is in [DEVIATIONS.md](https://github.com/lin-nie/SiMDex/blob/main/DEVIATIONS.md).

## Your own robot data

1. **Convert** it to the SiMDex format ([format/simdex_format_v0.1.md](https://github.com/lin-nie/SiMDex/blob/main/format/simdex_format_v0.1.md)).
   - A LeRobot dataset with a URDF takes one command. It downloads only the episodes you name (from
     the Hugging Face Hub; a local folder works too), converts them and checks every file. Here two
     episodes of a Unitree H1-2 (Humanoid Everyday's H1) putting a bag of coffee beans into a
     container (about 240 MB to download; 20 s in our test):

     ```bash
     simdex convert lerobot --dataset USC-PSI-Lab/humanoid-everyday --spec humanoid_everyday_h1 \
         --episodes 3764 3765 --out ~/simdex_demo/h1
     ```

     `--list` instead of `--episodes ... --out ...` shows the episodes the spec keeps, by task, and
     downloads only the dataset's small `meta/` folder. From the Hub the episodes must be named
     (`--all` converts every one, which downloads all of them: hundreds of GB for Humanoid Everyday).

     `--spec` is the name of a bundled spec
     ([configs/lerobot/](https://github.com/lin-nie/SiMDex/tree/main/configs/lerobot/): `sharpadex_wave`
     for SharpaDex v1.0, `humanoid_everyday_h1` for the H1 episodes of Humanoid Everyday, a Unitree H1-2
     with Inspire hands, `unitree_g1_wbt_inspire` and `unitree_g1_wbt_brainco` for Unitree's
     `G1_WBT_Inspire_*` and `G1_WBT_Brainco_*` datasets, a Unitree G1 with Inspire or BrainCo hands) or a
     JSON file of your own. A spec maps the dataset's columns to the URDF's joints and names the wrist
     and fingertip links; its fields are described at the top of
     [simdex/sources/lerobot.py](https://github.com/lin-nie/SiMDex/blob/main/simdex/sources/lerobot.py).
     `--suggest-axes` estimates the wrist frame from the URDF. For a dataset inside a folder of a Hub
     repository, add the folder: `--dataset OWNER/NAME/FOLDER`.
   - Anything else: give your AI coding assistant [prompts/convert_to_simdex.md](https://github.com/lin-nie/SiMDex/blob/main/prompts/convert_to_simdex.md),
     [tools/simdex_check.py](https://github.com/lin-nie/SiMDex/blob/main/tools/simdex_check.py) and your data. The prompt asks it to write a
     converter, check its output, and draw the fingertips on your video.
2. **Check** the files (the LeRobot command already did): `simdex check OUT` (or
   `python tools/simdex_check.py OUT`, a single file that needs only NumPy).
3. **Search** a human pool with a converted episode (the convert command prints its path). The
   demo's small pool is in `~/simdex_demo/pool` once `simdex quickstart` or `simdex demo` has run:

   ```bash
   simdex search --pool ~/simdex_demo/pool ~/simdex_demo/h1/humanoid_everyday_h1/episode_003764.simdex.npz
   ```

   It prints the three most similar human clips, as in the demo, and writes them next to the robot
   clip in `simdex_result.mp4` (in the current folder; `--video PATH` to choose). Or open your
   episodes in the page: `simdex app --pool ~/simdex_demo/pool --examples ~/simdex_demo/h1`.

## A larger human pool

The demo's pool holds 177 EgoDex episodes. For the whole test split (3,243 episodes, about 17 GB) or
all of EgoDex, download it from Apple yourself:
[apple-aiml-research/ml-egodex](https://github.com/apple-aiml-research/ml-egodex) lists the files.
Unzip them into one folder, then build the pool on your machine.

- `simdex fetch egodex --out DIR --split test --tasks all --per-task 0` downloads a whole split's
  files from Apple's zip into such a folder (`--only hdf5` for the pose files alone).
- Paths come from environment variables (or a file named by `SIMDEX_PATHS`, see
  [paths.env.example](https://github.com/lin-nie/SiMDex/blob/main/paths.env.example)): `EGODEX_DIR`
  for EgoDex, `SIMDEX_WORK` for outputs, `SHARPADEX_DIR` for SharpaDex.

```bash
export EGODEX_DIR=/path/to/EgoDex SIMDEX_WORK=/path/to/work
simdex convert egodex --split test --workers 16          # -> $SIMDEX_WORK/cache/egodex_simdex/test
simdex pool --src $SIMDEX_WORK/cache/egodex_simdex/test --out $SIMDEX_WORK/pools/egodex_test --workers 16
simdex flow cache --pool $SIMDEX_WORK/pools/egodex_test --workers 16      # Stage III
simdex selfcheck $SIMDEX_WORK/pools/egodex_test --n 200                    # human-to-human check
simdex app --pool $SIMDEX_WORK/pools/egodex_test --examples ~/simdex_demo/sharpadex_simdex
```

For all of EgoDex (338,234 episodes; the pose files alone are about 440 GB unpacked):

- Convert every part (`--split test`, `part1` ... `part5`, `extra`) and give `simdex pool` one `--src`
  per part.
- EgoDex numbers its episodes again in every part, so outside the test split the episode IDs carry
  the part: `part2/<task>/<n>`.
- In a pool this large, Stage I keeps 1.57% of the clips as candidates (1.1 million) instead of
  10,000, so that the many clips that share one instruction do not crowd out the ones that move more
  alike ([DEVIATIONS.md](https://github.com/lin-nie/SiMDex/blob/main/DEVIATIONS.md), D18).
- On a 36-core server a search then takes about 4 s once the pool (41 GB) is open and in memory.

What the two pools take, as measured on a 36-core server with a fast connection and 16 workers
(your times will differ):

| | Test split | All of EgoDex |
|---|---|---|
| Download from Apple | 17 GB (pose files alone: 4 GB) | 1.9 TB (pose files alone: 440 GB) |
| Disk: converted files + pool | 0.2 GB + 0.4 GB | 23 GB + 41 GB |
| Build: `simdex convert` + `simdex pool` | 10 s + 1.3 min | 17 min + 80 min |
| Memory to build the pool | 4 GB | 78 GB |
| One search (Stage I and II, pool in memory) | 0.2 s | 4–5 s |
| Memory to search | 2 GB | 21 GB |
| `simdex search` from start to finish | 10 s | 20 s |

- The pose files alone are enough to build a pool. The videos are needed for Stage III, and to show
  the human clips as filmed (without them, `simdex search` draws the hands).
- Stage III's cache for the test split (`simdex flow cache`) takes another 11 minutes and 0.1 GB; for
  all of EgoDex we have not built it.
- `simdex search` also loads the sentence encoder (about 6 s) and writes the video.

To search every frame of SharpaDex episodes (from a clone of this repository):

```bash
python scripts/download_sharpadex.py --local-dir $SHARPADEX_DIR --numeric  # about 42 GB
simdex convert sharpadex --workers 16                    # -> $SIMDEX_WORK/cache/sharpadex_simdex
simdex mine --pool $SIMDEX_WORK/pools/egodex_test --season TASK/SEASON --flow --workers 12 \
    --out $SIMDEX_WORK/runs/RUN --csv                    # every frame of a season as an anchor
simdex figures run-report --run $SIMDEX_WORK/runs/RUN --out report.md
```

`simdex mine` writes one table row per retrieved human clip and anchor (`per_anchor.parquet`: anchor,
human episode and frame, mirrored or not, the score and rank of every part, Stage III score) and the
union over anchors (`mined.parquet`).

## Tests

From a clone of this repository:

```bash
pip install -e ".[test]"
make check
```

Unit tests of the descriptor maths, the pool, the three stages, the converters, the format checker on
good and bad examples ([tools/make_example.py](https://github.com/lin-nie/SiMDex/blob/main/tools/make_example.py)) and the demo page. Tests that
need EgoDex or SharpaDex are skipped when the data is not there.

## License

The code in this repository is released under the
[Apache License 2.0](https://github.com/lin-nie/SiMDex/blob/main/LICENSE). Apache-2.0 covers the code
only. It does not cover the project page in `docs/`: the page's images and videos come from other
sources and have their own licences. Nor does it cover the EgoDex and SharpaDex data, which are under
their own licences, listed below.

## Data and licences

- **EgoDex** by Apple ([apple-aiml-research/ml-egodex](https://github.com/apple-aiml-research/ml-egodex)):
  available under [CC BY-NC-ND](https://github.com/apple-aiml-research/ml-egodex#license) terms. This
  repository contains no EgoDex data; `simdex demo`, `simdex quickstart` and the converters read it
  from Apple's release on your machine.
- **SharpaDex v1.0** by Sharpa Robotics
  ([Sharpa-Robotics/SharpaDex-v1.0](https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0)):
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use with attribution.
- **Humanoid Everyday**
  ([USC-PSI-Lab/humanoid-everyday](https://huggingface.co/datasets/USC-PSI-Lab/humanoid-everyday), used
  by an example spec): Apache-2.0.
- **Unitree G1 datasets** by Unitree Robotics ([unitreerobotics](https://huggingface.co/unitreerobotics):
  `G1_WBT_Inspire_*` and `G1_WBT_Brainco_*`, used by two example specs): Apache-2.0.
- Robot models are downloaded at run time from their repositories at fixed commits and checked by
  SHA-256: the Sharpa Wave hands (sharpa-urdf-usd-xml, Apache-2.0), the Unitree H1-2, the G1 and its
  BrainCo hands (unitree_ros, BSD-3-Clause) and the Inspire hands (xr_teleoperate, Apache-2.0).

## Citation

```bibtex
@misc{lin2026simdex,
  title         = {SiMDex: Mining Similar Egocentric Videos for Cross-Embodiment Dexterous Manipulation},
  author        = {Nie Lin and Takehiko Ohkawa and Sijin Chen and Ruoshi Wen and Zhuohang Li and Liqun Huang and Zhengming Zhu and Yiming Bao and Yunfei Li and Minjie Cai and Xiao Ma and Wei Xu and Yoichi Sato},
  year          = {2026},
  eprint        = {2608.04196},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2608.04196},
}
```
