# rollout-diff

**A git diff for robot runs.** Give it two videos of the same robot job — a good run and a new one — and it tells you, in plain words, what changed: where the new run is slower, where it does something extra (a retry), what it skips, whether it stops early — and, if you name the object, whether it ends where it should.

![rollout-diff: two policy runs side by side, walked along the alignment](docs/demo.gif)

```text
$ rollout-diff "data/bb/b1#7" "data/bb/b2#5" --floor floor_bb.json --out report.html
rollout-diff  A data/bb/b1#7 (7.5 s)  B data/bb/b2#5 (19.1 s)
  SLOW STEP   A 4.4-7.4 s took 14.7 s in B, normally 3.0 +/- 0.10 s
  MORE TIME   +11.9 s at A 7.0-7.4 s (B 6.7-19.0 s): 2.6 s slower, 9.3 s extra
Result: FAIL
```

That is a real SmolVLA policy run: it reaches the switch like the good run, then keeps working at it for 12 more seconds (checked frame by frame). A run FAILs when it does something *different* (extra motions, skipped parts, an early end, the object in the wrong place); being only *slower* fails only with a calibration, which learns how much good runs vary. The exit code is 0 for PASS and 1 for FAIL, so it can gate automatic tests.

The HTML report shows both runs side by side, kept in sync by the alignment, with a timeline of the differences:

![HTML report](docs/report.png)

## Why

Physical-AI teams compare robot runs all the time ("is policy v2 better than v1, and where?"), and factories chase cycle time ("which motion got 2 s slower?"). Video tools for factories exist but are closed and built for human workstations; robot learning papers line runs up inside their own evaluations, but there was no open tool for it. Learned policies never repeat exactly, so their logs are hard to compare — video works for any robot.

## How it works

1. **Frames** at 10 fps from a video file or a [LeRobot](https://github.com/huggingface/lerobot) dataset episode.
2. **Fingerprints** per frame from DINOv2-small: the global token (`--fp global`), or the patch tokens minus the static scene (`--fp residual`) when the robot is small in the picture and the scene would dominate.
3. **Still frames** at the start and end are trimmed (robots wait different times before moving).
4. **Dynamic Time Warping** lines the runs up: every moment of B is paired with the matching moment of A, even when B is slower. The warp is limited to a band, so a real failure cannot be hidden by stretching time, and B may stop early.
5. **Labels without an LLM:** one moment of A matched to many of B is *slower* (looks alike) or *extra* (looks different); the reverse is *faster* or *skipped*. Neighbouring labels at the same place become one line: "+11.9 s at A 7.0–7.4 s".
6. **Calibration (optional, recommended):** `rollout-diff calibrate` learns from good runs how long every step normally takes. A step is flagged only when it is clearly outside that band (robust z-score; the threshold is the largest value any good run reaches in leave-one-out, ×1.1).
7. **Object check (optional, `--object cube --target basket`):** the fingerprints follow the arm, so a run where the arm moves normally but the object ends up somewhere else looks fine to them. With `--object`, an open-vocabulary detector ([Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) tiny, Apache-2.0) finds the object by name every 0.5 s, and frame by frame where it matters. The object is what the robot moves: at A's start, boxes that are still in the same place at A's end (the basket, the table) are ignored; the object's size and shape are learned from the rest, and only boxes like it count. B fails when the object ends outside the target (it ends inside in A) — or, without `--target`, more than 3 object sizes from where it ends in A — or when it is gone at the end. The item says when: "it arrives there at B 4.9 s", "last seen at B 4.1 s".

## Install and use

Needs Python 3.10+, a CUDA GPU, and internet on the first run (DINOv2 weights via `torch.hub`; Grounding DINO via Hugging Face for `--object`).

```bash
pip install -e .            # or  pip install -e ".[objects]"  for --object

# compare two runs (video files, or LeRobot folder#episode)
rollout-diff good.mp4 new.mp4 --out report.html --json diff.json
rollout-diff "data/bb/b1#7" "data/bb/b2#5" --cam top --fp residual --out report.html

# learn "normal" from good runs of the same job, then compare against it
rollout-diff calibrate REF GOOD1 GOOD2 GOOD3 ... --out floor.json
rollout-diff REF NEW --floor floor.json --out report.html

# also check where the object ends (about 20 s more per run on a laptop GPU)
rollout-diff good.mp4 new.mp4 --object cube --target basket --out report.html
```

Main options: `--cam` (camera of a LeRobot dataset), `--fp global|residual`, `--min` (hide items shorter than this, default 1 s), `--alike` (when matched frames count as alike; set by `--floor`), `--end-check` (experimental, see below), `--object` / `--target` (object check: name the object simply, e.g. `cube`, and leave out its colour if it varies between runs).

## Results (all measured, nothing tuned on the test runs)

**1. Human-driven robot** — `lerobot/svla_so101_pickplace`, 50 runs of "put the lego brick into the box", side camera.

| Test | Result |
| :--- | :--- |
| Edited copies of a run (slowed, part replayed, stopped at 60 %) | SLOWER, EXTRA and ENDS EARLY found at the right second (easy: exact copies) |
| Per-step timing: 39 good runs to learn, 10 unseen good runs spread over the session | **0 of 10** false alarms |
| Same 10 runs with a smooth slowdown planted in the middle | **+2 s: 10 of 10**, always at the right place · +1 s: 3 of 10 · +0.5 s and +0.3 s: 0 of 10 |
| `rollout-diff calibrate` on the 39 runs, then the 10 unseen runs | 9 of 10 PASS (the 10th: one 3 s step took 3.7 s, normally 2.9 ± 0.15 s) |

A person's timing varies by about ±0.15 s per second of task, and some good runs hesitate for up to a second, so slowdowns under about 1 s are inside normal behaviour here. The operator also got slower over the session (median run 5.9 s in the first 10 episodes, 7.7 s in the last 10): test runs must be spread over the whole session, or the tool correctly flags the drift.

**2. Real AI-policy runs** — `villekuosmanen/eval_busybox_left_toggle_up_smolvla_*`, SmolVLA at checkpoint 10 000 and 20 000, "turn the left toggle switch up", 58 runs, top camera.

* The global fingerprint failed in this view (the busybox fills the picture; the token changes only 0.004–0.01 per frame) — the residual fingerprint fixed it.
* It finds retries: fastest vs longest run → "+20 s extra at the switch", confirmed on the frames.
* With a calibration from 6 short runs: a short run of the other checkpoint PASSes; long runs FAIL with the step and the extra seconds named.
* Checkpoint 10 000 vs 20 000 against one reference run: median run 13.7 s vs 11.6 s, runs with ≥ 1 s of retries 45 % vs 38 %. The newer checkpoint looks a little better, but with 29 runs each that is not convincing — the recording session mattered more (same checkpoint: about 8 s runs at 10:30, about 19 s at 11:12).

**3. End-state check (experimental, `--end-check`)** — compares B's final view with A's on the patches where A's task changed the scene (first vs last frame). On the lego runs: all 10 unseen real ends pass, but only 5 of 10 synthetic "brick never moved" ends are caught. On the busybox runs it cannot work: the gripper still covers the switch when recording stops. A dependable success check needs object-level detection.

**4. A third setup: harder** — `anuma/so101_tray_red`, 50 human runs of "pick up the red cube and place it in the tray", fixed overhead camera (`experiments/tray_eval.py`). Calibrated on the 25 even-numbered runs only, tested on the 25 odd-numbered ones.

| Test | Global fingerprint | Residual fingerprint |
| :--- | :---: | :---: |
| Unseen good runs flagged | 5 of 25 | 4 of 25 |
| Planted +1 / +2 / +3 s slowdown caught | 8 / 13 / 17 of 25 | 8 / 11 / 16 of 25 |
| … at the right place | 2 / 6 / 8 | **6 / 10 / 15** |
| Changed scene (blue distractor, tray moved) flagged | 31 of 50, 9 of 20 | 20 of 50, 0 of 20 |

* The residual fingerprint is the right choice here: its catches are almost always at the planted slowdown, and it mostly ignores the changed scenes (the job itself was done the same way).
* The 4 flagged good runs are real deviations, not tool errors: e.g. run 11 spends 2.4 s longer in the first reach (checked on the frames).
* Weaker than on the first dataset (+2 s: 10 of 25 vs 10 of 10), because here the cube starts at a different place in every run, so the motion itself differs between good runs. The tool fits best when runs start from the same layout, as in a production cell; with varied layouts it needs more calibration runs or one reference per layout.

**5. Real failures, on plain mp4 files** — `ewinchell07/so101-spinning-table-success-head-wrist` (25 successes) and `-failures` (3 real failures), "pick the block off the spinning table and put it in the basket", head camera. The runs were exported as ordinary `.mp4` files (`experiments/export_mp4.py`) and checked with the `rollout-diff` command only (`experiments/spin_eval.sh`): calibrated on the 13 even-numbered successes, tested on the other 12 successes and the 3 failures.

| Test | Global fingerprint | Residual fingerprint |
| :--- | :---: | :---: |
| Unseen successes flagged | 3 of 12 | 4 of 12 |
| **Real failures caught** | **2 of 3** | 0 of 3 |

* Caught: one failure skips the carry-to-basket part ("SKIPPED: B skips A 6.1–7.9 s", animation below); another is slow at the grasp.
* Missed: the run that knocks the block off the table. The arm's motion looked normal; only the outcome was wrong, and the experimental end-state check did not catch it either. The object check (section 6) catches it.
* The 3 flagged successes are real deviations (a slow grasp, a run recorded 3.3 s shorter), but they show the price: on this small set, catching failures by motion alone costs false alarms. Only 3 labelled failures exist in public data for this setup, so these numbers are indicative, not proof.

**6. Object check: where does the object end up?** (`--object`, `--target`) The run that section 5 missed, checked with the object check:

```text
$ rollout-diff data/spin/mp4/ok_00.mp4 data/spin/mp4/fail_00.mp4 --object cube --target basket
  LESS TIME   -3.3 s at A 8.9-12.3 s (B faster)
  OBJECT      cube ends outside the basket (in A it ends inside); it arrives there at B 4.9 s
Result: FAIL
```

The cube falls off the turntable at 4.7 s and lands at 4.9 s. Without the object check, the only trace was the arm going home early at 6.6 s ("B faster"), which does not fail a run.

| Runs, against one good reference run | Good runs flagged | Failures flagged |
| :--- | :---: | :---: |
| Spinning table, `--object cube --target basket`: 24 other successes, 3 real failures | **0 of 24** | **3 of 3** |
| Spinning table, every one of the 25 successes as the reference in turn (motion and object check together, no calibration) | **0 of 600** | **75 of 75** |
| Tray, `--object "red cube" --target tray`: 10 good runs, and 10 runs with the tray moved and a blue distractor cube (all good) | **0 of 10**, 0 of 10 | – |
| Tray without `--target` | 0 of 10, 10 of 10 | – |
| Lego, `--object "lego brick"` | skipped: the brick is hidden inside the box at the end | – |

* The three failures: the knocked-off cube ("arrives there at B 4.9 s"), and two runs where the cube never reaches the basket ("last seen at B 4.1 s" and "9.5 s"; checked on the frames).
* Without `--target`, the end places are compared in the picture, so a moved tray counts as a different end. With `--target`, B passes when the object ends inside the target, wherever the target stands. The blue distractor cube was never taken for the red one.
* When the object check confirms the result, a video that is simply shorter does not fail: one success stops recording right after the drop, the others go on while the arm returns to rest. That difference is listed, but the run passes.
* Be careful with the spinning-table numbers: the rules for picking the object's box were set while looking at these runs (for "cube", the basket and the turntable often score higher than the cube, a flat strip of red tape was taken for a cube, and a cube seen at an angle looks taller). So they are not an unseen test. The tray runs are unseen, apart from the target rule.

## Gallery

| | |
| :---: | :---: |
| ![real failure: the block is never carried to the basket](docs/spin_fail01.gif) | ![tray: the reach takes 3 s longer](docs/tray_run11.gif) |
| **Real failure** (spinning table): B never carries the block to the basket → SKIPPED | **Tray**: B spends 3 s longer on the first reach → MORE TIME |
| ![lego: the gripper hovers before grasping](docs/lego_ep22.gif) | ![object check: the cube is knocked off the turntable](docs/spin_fail00_object.gif) |
| **Lego** (`--min 0.5`): the gripper hovers about 0.8 s longer before grasping | **Object check**: the cube is knocked off and lands outside the basket at B 4.9 s → OBJECT |

## Limits

* No success labels in most public data: short runs were *assumed* to be good. The experimental end-state check is weak; the object check is the dependable success check, when the object can be seen at the start of A and at the end.
* The object check learns the object's size and shape at the start of A, so the object must be visible there, and the camera fixed. It costs about 0.5 s per checked frame on a laptop GPU (about 20 s per run).
* Thresholds were measured on two datasets; calibrate on your own good runs (`rollout-diff calibrate`).
* The split between "slower" and "extra" is sensitive near the threshold; the total extra time at a step is not.
* One fixed camera per comparison. A camera that moved between sessions breaks the comparison (one busybox session was filmed from another angle).
* The LeRobot reader uses the first episode-index file of a dataset (enough for small datasets).
* Needs a CUDA GPU.

## Repository

```text
rollout_diff/      the package: core.py (reading, fingerprints, DTW, labels, calibration), objects.py (object check), report.py, cli.py
tests/             the object check's logic on made-up boxes (no model needed): python -m pytest tests
experiments/       the scripts behind the results above (spike_align.py --selftest checks the logic)
examples/          make_demo_gif.py (the animation above)
docs/PLAN.md       development log: every experiment, number and decision
```

To reproduce the experiments, download the datasets into `data/` with `huggingface_hub`:

```python
from huggingface_hub import snapshot_download
snapshot_download("lerobot/svla_so101_pickplace", repo_type="dataset", local_dir="data/svla_so101_pickplace")
# busybox sessions: data/bb/b0 .. b5, see docs/PLAN.md for the six dataset names (top camera is enough)
```

Data: the datasets used are Apache-2.0. DINOv2 and Grounding DINO: Apache-2.0. Licence of this code: not chosen yet (private repository).
