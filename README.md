<div align="center">

# diffvid

See where a new policy checkpoint behaves differently from your good runs: on every eval run, from a fixed camera, with no labels and no VLM.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/HassenFChouchene/diffvid/blob/main/LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)
[![Tests](https://github.com/HassenFChouchene/diffvid/actions/workflows/ci.yml/badge.svg)](https://github.com/HassenFChouchene/diffvid/actions/workflows/ci.yml)

[Example reports](https://hassenfchouchene.github.io/diffvid/demo/)

<img src="https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/hero_ur5e_sort.gif" width="720" alt="Universal Robots UR5e industrial cube sorting: unseen good run (PASS) vs failed policy rollout caught with INCOMPLETE, WRONG LAYOUT, and WRONG STATE boxes (FAIL).">

<sub>Universal Robots UR5e industrial sorting (taught from 6 good demos): unseen good run (<b>PASS</b>) vs failed rollout caught automatically (<b>FAIL</b>) — zero labels, zero VLM, 100% local GPU.</sub>

</div>

You have a robot with a fixed camera and a few runs where the job went right.
diffvid learns from those runs and then checks new ones, for example the rollouts of a new policy checkpoint.
For each run it tells you what ended up different and when: something left on the table, a cup in the wrong bin,
an object still in the gripper, a step that took 4 s longer.

It doesn't know what a cup is. It points at the spot and the second, and the HTML report shows you the frames.
There is no VLM and nothing to train. The models (DINOv2, Grounding DINO, SAM 2.1) are Apache-2.0.

**Everything runs on your own GPU: your videos never leave your machine.**

## Install

You need Python 3.10+ and an NVIDIA GPU. The models download on the first run.

```bash
pip install "diffvid[world]"
# or the newest code from GitHub:
pip install "diffvid[world] @ git+https://github.com/HassenFChouchene/diffvid.git"
```

The command is `diffvid` (the old name `rollout-diff` still works).

Try it on two public runs from the Hugging Face Hub, then open `report.html`:

```bash
diffvid "lerobot/svla_so101_pickplace#0" "lerobot/svla_so101_pickplace#12" --world-diff --out report.html
```

> **Windows (NVIDIA GPU):** `pip install torch` on Windows installs the CPU-only build by default.
> Install CUDA PyTorch first (otherwise runs will be very slow; `diffvid` warns if it detects CPU-only PyTorch):
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
> ```

## Teach once, check every run

```bash
# learn the task from a few good runs
diffvid teach good_runs/ --out task.teach

# check new runs against it
diffvid check task.teach eval_runs/ --out check.html --json check.json
```

This is the output for the run in the GIF above (taught from 5 good runs, with `--objects`):

```text
FAIL
UNEXPECTED   cyan area here (bottom) at the end; differs from all 5 good runs (unusual from B 5.1 s)
INCOMPLETE   region 1 (top) changed much less than in good runs (0 changed cells; good runs 11-19)
NOT PLACED   the cyan thing from top-left ends bottom, not in region 1 (SAM 2.1 track)
LESS TIME    -3.3 s at A 8.9-12.3 s (B faster)
```

Some things to know:

- 3 to 5 good runs are enough to start. The timing checks need at least 4.
- A run can be an mp4, a folder of mp4s, or a LeRobot dataset, local or on the Hugging Face Hub
  (`--episodes 0-19` picks the episodes; default is the first 5).
  `--cam` is optional: leave it out and `diffvid` picks a fixed (non-wrist) camera automatically and prints all available camera names so you can switch with `--cam <name>`.
- If `teach` reports `0 fixed end-state region(s)`, that is normal when objects return to their start spot or end in varying places — `check` still watches the workspace for `UNEXPECTED` leftovers and timing shifts.
- Every run gets PASS or FAIL and its own HTML report with both videos playing in sync.
  The exit code is 1 when a run fails, so you can use it in CI.
- `--ignore-distractors` (passed to `check` or `watch`) ignores unchanged tabletop distractors that were already present in the start frame and do not match the task objects.
- `--objects` (passed to both `teach` and `check`) also follows every object the robot moves with SAM 2.1. It catches more
  (wrong bin, dropped, still in the gripper, low-contrast items) but is about 4 times slower and fails more good runs on busy scenes.

## Live workcell QA (`diffvid watch`)

Monitor a fixed-camera workcell continuously with an Operator HMI, structured JSONL audit logs, cycle snapshots, and webhook alerts:

```bash
# live USB webcam or RTSP IP camera
diffvid watch task.teach --source 0 --port 8080 --out logs/
diffvid watch task.teach --source rtsp://camera/stream --webhook http://plc-gateway/hook --port 8080

# replay a folder of recorded episodes or a Hugging Face LeRobot dataset
diffvid watch task.teach --source eval_runs/ --speed 2.0 --loop --port 8080
```

Open `http://127.0.0.1:8080` for the live MJPEG feed, PASS/FAIL shift yield, annotated defect snapshots, and `/api/status` telemetry.

## What it reports

A **failure** makes the run FAIL:

| | |
| :--- | :--- |
| `UNEXPECTED` | something is left at the end where good runs leave nothing |
| `INCOMPLETE` | a region the good runs change barely changed |
| `WRONG TARGET` | an item ended in a different region than in the good runs |
| `WRONG STATE`, `WRONG SPOT`, `SPOT EMPTY` | a spot inside a region ends unlike in every good run: it looks different, changed where they don't, or stayed the same where they all change |
| `WRONG LAYOUT` | the overall arrangement in a region is unlike every good run's |
| `NOT PLACED`, `DROPPED`, `STILL HELD`, `WRONG POSE`, `NOT MOVED`, `EXTRA` | from `--objects`: what happened to one tracked object |

A **difference** is shown but the run still passes: `SLOWER`, `FASTER`, `SLOW STEP`, `UNUSUAL` (something odd seen during the run),
`SLIGHT SHIFT` and `POSE DIFF` (an object a bit off or tilted), and `ALREADY DONE` (the run started in the goal state).

## Examples

| | |
| :---: | :---: |
| ![Franka Emika Panda rope shaping failure](https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/hero_franka_rope.gif) | ![Dual-arm ALOHA ball-in-bowl failure](https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/hero_aloha_ball.gif) |
| **Franka Emika Panda** (TU Munich FIPER): deformable rope shaping — catches `WRONG STATE` and stuck-arm `INCOMPLETE`. | **Dual-Arm ALOHA** (`oopsie-data.com`): ball-in-bowl — flags `OBJECT LOST` at the exact drop second. |
| ![SO-101 mini-golf putting](https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/hero_golf_putting.gif) | ![Two grocery items put into the wrong bins](https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/v1_groceries_wrong_bin.gif) |
| **SO-101 Mini-Golf**: clean green turf vs missed white ball — single surgical `UNEXPECTED` box on every miss. | Two grocery items go into each other's bins. `WRONG TARGET` twice and `WRONG LAYOUT`. |
| ![The red cup ends next to the target cup](https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/v1_glasses_not_placed.gif) | ![The block slides off the turntable and out of view](https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/v1_spin_dropped.gif) |
| An ACT policy puts the red cup next to the target cup. `NOT PLACED` and `SLOW STEP`. | The block slides off the turntable and out of view. `DROPPED` at 9.6 s and `INCOMPLETE` for the basket. |
| ![Two unseen good runs that both pass](https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/v1_glasses_good_pass.gif) | ![A knocked cup and a slow step](https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/v1_glasses_unexpected.gif) |
| Two unseen good runs with the cup in different spots and arm paths. Both PASS. | A knocked cup and a step 4.3 s slower than normal. `UNEXPECTED`, `NOT PLACED`, `SLOW STEP`. |

The glasses runs come from a dataset that was not used while building the tool.

## How well it works

One setting for all tasks, measured with version 1.0.1 on an NVIDIA L4 with `experiments/check_eval.py`.
Tasks marked *dev* were used while building the rules, so treat them as less fair.
The two blind sets were run once, with no changes afterwards.

| Task | Failed runs caught | Good runs failed | Time per video |
| :--- | :---: | :---: | :---: |
| Dish tidy-up (BotFails) | 10 / 10 | 0 / 5 | 11.3 s |
| Set the table (BotFails) | 7 / 9 | 0 / 5 | 6.9 s |
| Fruit and veg sorting *(dev)* | 12 / 15 | 0 / 5 | 6.7 s |
| Groceries sorting *(dev)* | 4 / 5 | 0 / 5 | 9.8 s |
| Spinning table *(dev)* | 3 / 3 | 0 / 2 | 5.2 s |
| Stacking cups (ACT and Diffusion policies) | 11 / 13 | 1 / 12 | 5.3 s |
| Screws sorting | 7 / 10 | 2 / 2 | 8.4 s |
| **Main 7 tasks** | **54 / 65** | **3 / 36** | |
| Blind: Kapla tower | 6 / 7 | 0 / 4 | 9.8 s |
| Blind: piling glasses | 7 / 8 | 0 / 6 | 4.4 s |
| **Blind 2 tasks** | **13 / 15** | **0 / 10** | |

On the main tasks it pointed at the right spot for 50 of 73 labelled faults, and made 12 wrong claims in total.

With `--objects` it catches more (58 / 65 main, 14 / 15 blind) but fails more good runs (12 / 36 main, mostly the busy dish and
groceries scenes; 1 / 10 blind) and takes about 31 s per video. Use the default for a quick check and `--objects` when you want to dig in.

It is still weak on very small parts (10 px screws), on clear glass in front of a busy background, and on two look-alike objects that swap places.

<details>
<summary>Older results (two-video mode and timing)</summary>

Two-video mode, 41 new pairs never seen before (30 real differences, 15 good-vs-good pairs):
20 of 30 differences found at the right place and time, 29 false items, 4 of 15 good pairs flagged.
On the 62 pairs used to set it up: 41 of 50 found, 16 false items, 3 of 20 good pairs flagged.

| Setup | Failures caught | Good runs with something reported |
| :--- | :---: | :---: |
| Spinning table (set up here) | 3 of 3 | 0 of 14 |
| Pouring coffee, BotFails (set up here) | 15 of 15 | 3 of 13 |
| Changed scene in a fixed cell: extra object, moved tray | 20 of 20 | – |
| Lego, busybox switch, buttons (good runs only) | – | 0 of 23 |
| Household data with a different layout every run (ViFailback, MolmoAct, SO-101) | about 85 of 100 | about half |

Timing on 50 human runs of a lego pick and place (`lerobot/svla_so101_pickplace`): 0 of 10 unseen good runs flagged;
a planted 2 s slowdown was found 10 of 10 times at the right place, 1 s only 3 of 10 times.
Comparing SmolVLA checkpoints 10 000 and 20 000 on a busybox switch, the median run went from 13.7 s to 11.6 s,
but the recording session mattered more than the checkpoint.

Tried and switched off: video-only arm diff (`--arm-diff`, 0 of 4 blind arm differences caught, 6 extra false items)
and monocular depth (16 of 22 good runs flagged).

</details>

## How it works

1. Grounding DINO finds the robot in every frame and SAM 2.1 cuts it out. That gives a start and an end picture of the scene without the robot.
2. Start and end are compared on a 32 × 32 grid with DINOv2 features and colour.
3. From the good runs it learns which regions change, what they look like at the end, and how much that varies.
   Every threshold comes from leave-one-out over the good runs, so nothing is set by hand per task.
4. A new run fails when its end falls outside what the good runs did.
5. Timing: a DINOv2 fingerprint per frame, lined up with a good run by dynamic time warping.

With `--objects`, SAM 2.1 video follows each moved object forwards and backwards to see where it ends up.

## Comparing just two runs

Without teaching, you can compare one good run with one new run:

```bash
diffvid good.mp4 new.mp4 --world-diff --out report.html
diffvid good.mp4 new.mp4 --world-diff --also good2.mp4 good3.mp4 --out report.html   # more good runs, fewer false alarms
diffvid "lerobot/svla_so101_pickplace#0" "lerobot/svla_so101_pickplace#12" --world-diff --out report.html
diffvid batch ckpt10k/ ckpt20k/ --episodes 0-19 --pair start --out dashboard/ --markdown summary.md
```

This mode reports `MISSING OUTCOME`, `EXTRA CHANGE`, `WRONG PLACE`, `OBJECT LOST`, `OBJECT DIFF`, `END DIFF`, `ARM DIFF`
(from joint angles, when the dataset has them) and the timing items `MORE TIME`, `LESS TIME`, `SKIPPED`, `ENDS EARLY`.
It warns when the two runs don't start from the same scene. `batch` writes a dashboard for a whole folder or dataset.

From Python:

```python
import diffvid as rd

d = rd.diff("good.mp4", "new.mp4", world_diff=True)
print(d.items)
d.save_html("report.html")
d.save_video("diff.gif")
```

`diffvid --help`, `diffvid teach --help` and `diffvid check --help` list all options.

## Limits

- One fixed camera. Wrist cameras and other moving cameras don't work.
- All runs should start from the same kind of scene. If every run starts with a different layout, good runs really do differ, and you will see those differences.
- A mistake that leaves nothing behind (pressing the wrong button) only shows up in the timing, or in the arm path when joint angles are recorded.
- Small things inside the gripper are hidden together with the robot.
- The robot cut-out can miss parts of a dark arm on a dark table; leftovers can show up as small false changes.

## Data and licences

The GIFs, the example reports and the benchmark use Apache-2.0 datasets from the Hugging Face Hub:
[BotFails](https://huggingface.co/datasets/kantine/BotFails),
[piling glasses](https://huggingface.co/datasets/kantine/piling_glasses) and its [ACT evaluations](https://huggingface.co/datasets/kantine/eval_act_piling_glasses),
[Kapla tower](https://huggingface.co/datasets/kantine/so100_kapla_tower6) and its [anomaly set](https://huggingface.co/datasets/kantine/so100_kapla_tower6_anomaly),
the [spinning table](https://huggingface.co/ewinchell07) sets and
[lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace).
The older results also use [busybox evaluations](https://huggingface.co/villekuosmanen), [anuma/so101_tray_red](https://huggingface.co/datasets/anuma/so101_tray_red),
ViFailback and MolmoAct; check their licences before reusing those videos.

Models: DINOv2, Grounding DINO tiny, SAM 2.1 small and LocoTrack-S, all Apache-2.0.

## For teams & DiffVid Edge Pro

The core CLI (`diffvid`) is Apache-2.0 open source. If you run production robot workcells (UR, Franka, KUKA, ALOHA) or high-volume policy evals:

- **Free 5-video audit:** send 3 good + 2 failed fixed-camera clips from your cell and receive an interactive HTML failure report within 24 hours (runs 100% offline).
- **DiffVid Edge Pro:** distilled 3.8 MB robot-cutout model (replaces Grounding DINO + SAM 2.1, **3.4× less VRAM at 1.27 GB**, faster per-cycle QA), on-prem Docker deployment, live Operator HMI, and PLC/webhook integration.
- **Pilots & tuning:** 4-week on-site or remote pilot tuned to your cameras, lighting, and tasks.

Get in touch through the contact links on [the author's GitHub profile](https://github.com/HassenFChouchene).

## Citation

```bibtex
@software{chouchene2026diffvid,
  author  = {Chouchene, Hassen F.},
  title   = {diffvid: A git diff for robot runs},
  year    = {2026},
  url     = {https://github.com/HassenFChouchene/diffvid},
  license = {Apache-2.0}
}
```

The code is under the [Apache License 2.0](https://github.com/HassenFChouchene/diffvid/blob/main/LICENSE). Contributions are welcome, see [CONTRIBUTING.md](https://github.com/HassenFChouchene/diffvid/blob/main/CONTRIBUTING.md).
