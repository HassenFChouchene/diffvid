<div align="center">

# rollout-diff

**A git diff for robot runs.**

Two videos of the same robot job in, the differences out:<br>
which change in the world is missing, which one is extra, which object left its spot or went out of view, and when,
plus where the new run is slower. It names <i>where</i> and <i>when</i>, not <i>what</i>: it does not know a cube or a spill.

![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)
[![Tests](https://github.com/HassenFChouchene/diffvid/actions/workflows/ci.yml/badge.svg)](https://github.com/HassenFChouchene/diffvid/actions/workflows/ci.yml)
![no LLM, no VLM](https://img.shields.io/badge/no-LLM%20%2F%20VLM-2ea44f)
![no training needed](https://img.shields.io/badge/training-not%20needed-2ea44f)
![models Apache-2.0](https://img.shields.io/badge/models-Apache--2.0-blue)
![input mp4 or LeRobot](https://img.shields.io/badge/input-mp4%20%7C%20LeRobot-orange)

<p>
  <a href="https://hassenfchouchene.github.io/diffvid/demo/"><b>▶ Try live interactive reports (no install)</b></a>
  &nbsp;&middot;&nbsp;
  <a href="https://colab.research.google.com/github/HassenFChouchene/diffvid/blob/main/examples/rollout_diff_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" valign="middle"></a>
</p>

<img src="docs/v1_hero_spin_table.gif" width="680" alt="A taught good run and a failed run side by side: the cube is knocked onto the table, SAM 2.1 tracks its trajectory, and the basket stays empty">

<sub><b>What happened:</b> in run B the cube is knocked off the turntable onto the table and never reaches the basket.<br>
<b>What rollout-diff v1.0.0 reports:</b> SAM 2.1 tracks the cube from the turntable to the table (<code>NOT PLACED</code>),
flags the extra object on the table (<code>UNEXPECTED</code>), and marks the untouched basket (<code>INCOMPLETE</code>).</sub>

</div>

```text
$ rollout-diff teach good_runs/ --objects --out spin.teach
$ rollout-diff check spin.teach fail_00.mp4 --objects --out report.html
  FAIL
  UNEXPECTED   cyan area here (bottom) at the end; differs from all 5 good runs (unusual from B 5.1 s)
  INCOMPLETE   region 1 (top) changed much less than in good runs (0 changed cells; good runs 11-19)
  NOT PLACED   the cyan thing from top-left ends bottom, not in zone 1 (SAM 2.1 track)
  LESS TIME    -3.3 s at A 8.9-12.3 s (B faster)
```

## What it finds

| | |
| :---: | :---: |
| ![Dual-arm groceries sorting: both items placed into the wrong bins](docs/v1_groceries_wrong_bin.gif) | ![Unseen blind ACT piling glasses: tipped cup beside target](docs/v1_glasses_not_placed.gif) |
| **What happened:** dual-arm robot swaps two grocery items into each other's bins (`BotFails`). **Reported:** `WRONG TARGET` ×2 with SAM 2.1 tracks into both wrong bins + `WRONG LAYOUT` | **What happened:** unseen blind ACT policy rollout (`kantine/piling_glasses`) tips the red cup beside the target cup. **Reported:** `NOT PLACED` with SAM 2.1 track + `SLOW STEP` |
| ![Spinning table: cube slides off table out of view](docs/v1_spin_dropped.gif) | ![Unseen blind good run: clean PASS with zero false alarms](docs/v1_glasses_good_pass.gif) |
| **What happened:** the block leaves the turntable and slides off the top edge out of frame. **Reported:** `DROPPED` at 9.6 s (SAM 2.1 track) + `INCOMPLETE` in the basket | **What happened:** unseen blind good run (`kantine/piling_glasses`) with shifted cup spot and different arm path. **Reported:** `PASS · 0 FAILURES` |

| Item | Meaning |
| :--- | :--- |
| `MISSING OUTCOME` | a change the good run makes in the world (start vs end) has no partner in B |
| `EXTRA CHANGE` | B changes a spot of the world that the good run leaves alone |
| `WRONG PLACE` | a similar change, but on another surface or far away |
| `OBJECT LOST` | something that left its spot in B is no longer seen before the end (it fell out of view, or is hidden), clearly earlier than in the good run |
| `OBJECT DIFF` | 32 × 32 robot-free start/end object diff (`--channels` or `--mask-model`): moved here, moved away, appeared, removed, or ended in a different state/pose |
| `END DIFF` | persistent end-state difference on the spatial heatmap; every separate differing spot gets its own box and onset time |
| `ARM DIFF` | arm path diverges from A (automatic when LeRobot `observation.state` joint angles exist; opt-in `--arm-diff` on video-only runs) |
| `MID-RUN DIFF` | localized divergence during the run (or, with `--world-diff`, when something left its spot followed with SAM 2.1) |
| `SAME OUTCOME` | the same result, just a bit shifted: listed for information, never an alarm |
| `MORE TIME` / `LESS TIME` / `SKIPPED` / `ENDS EARLY` | timing: where B is slower, faster, skips a part or stops early |

## Why it is different

* **It reports where and when, not what.** There is no object recognition and no language model: it never says "cube" or "spill". It says which spot of the world changed, whether the good run made the same change, and when. Naming what it was is left to you (the report shows the frames).
* **It compares what each run changed in the world, with the robot cut out.** Comparing frames directly raises an alarm every time the arm is 3 cm to the left. rollout-diff removes the robot, takes what each run changed between start and end, and pairs A's changes with B's one to one. "The same cube, 5 % of the picture further left" is the same result, not a difference.
* **Nothing to train, no language model.** Open models only (DINOv2, Grounding DINO tiny, SAM 2.1 small, all Apache-2.0) plus plain geometry: it runs on any robot without data collection.
* **It says *when*.** Dynamic time warping lines the two runs up, so every item comes with the second it happens in A and in B, and the HTML report plays both runs in sync.
* **Normal variation is learned from good runs, not guessed.** Give it a few more good runs (`--also`): a change counts only if most good runs make it, and an extra change in B only if no good run makes it.
* **Honest about its limits.** Moving or wrist cameras are detected and refused, and the numbers below include the setups where it does not work well yet.

### Why not just ask a VLM or watch videos by hand?

| | Manual watching | Cloud VLM / LLM | **rollout-diff** |
| :--- | :---: | :---: | :---: |
| **Synced exact timestamps & boxes** | slow & subjective | often hallucinates | **exact DTW step + bounding box** |
| **Cost & privacy** | engineer hours | API cost, videos leave lab | **Free · 100% local & offline** |
| **Consistency across 50 runs** | human fatigue | prompt-sensitive | **deterministic (Apache-2.0)** |
| **Whole-checkpoint summary** | spreadsheet | manual prompting | **`rollout-diff batch` dashboard + PR table** |

## Quick start

Needs Python 3.10+ and a CUDA GPU. Models are downloaded on the first run (DINOv2 via `torch.hub`, Grounding DINO and SAM 2.1 via Hugging Face).

```bash
# Install directly from GitHub (works immediately; PyPI release coming via CI)
pip install "rollout-diff[world] @ git+https://github.com/HassenFChouchene/diffvid.git"
# or from source: git clone https://github.com/HassenFChouchene/diffvid && cd diffvid && pip install -e ".[world]"

# what changed in the world, plus timing
rollout-diff good.mp4 new.mp4 --world-diff --out report.html

# better: several good runs, so normal variation between good runs is not reported
rollout-diff good.mp4 new.mp4 --world-diff --also good2.mp4 good3.mp4 --out report.html

# directly from a Hugging Face Hub LeRobot dataset (v2.x or v3.0 — downloads only the 2 episodes!)
rollout-diff "lerobot/svla_so101_pickplace#0" "lerobot/svla_so101_pickplace#12" --world-diff --out report.html

# or a local LeRobot folder: folder#episode and the camera name
rollout-diff "data/my_dataset#0" "data/my_dataset#12" --cam top --world-diff --out report.html

# timing + spatial diff only (faster, no robot cut-out)
rollout-diff good.mp4 new.mp4 --out report.html --json diff.json

# export a shareable side-by-side synced clip (.mp4 or .gif) for Slack / PRs / X
rollout-diff good.mp4 new.mp4 --world-diff --video diff.mp4

# batch checkpoint dashboard: compare a reference or whole folder/dataset at once
rollout-diff batch good.mp4 eval_runs/ --world-diff --out dashboard/
rollout-diff batch ckpt10k/ ckpt20k/ --episodes 0-19 --pair start --out dashboard/ --markdown pr_summary.md
# --pair start: each B run is compared with the A run that started most alike; B runs no A run starts like are skipped
# CI gate on learnt step timing: rollout-diff batch good.mp4 eval_runs/ --floor floor.json --reports diff --out dashboard/
```

**Or use the 3-line Python API:**

```python
import rollout_diff as rd

d = rd.diff("good.mp4", "new.mp4", world_diff=True)
print(d.badge, d.active_delta_s, d.items)
d.save_html("report.html")    # interactive synced scrubber
d.save_video("diff.gif")      # shareable .mp4 or .gif clip
# d.log_wandb()               # optional 1-line Weights & Biases logging
```

If the two runs start from different layouts (frame 0 differs), rollout-diff automatically prints a **`Start scenes differ`** warning and adds a banner to the HTML report so layout differences are never mistaken for execution bugs.

The interactive HTML report shows both runs side by side in sync, with clickable findings, SAM 2.1 object trajectories, a difference heatmap, flicker view, and a timeline sparkline:

![HTML report](docs/report.png)

## Teach once, check every run

When start layouts differ from run to run (household tasks, bin sorting, stacking, cloth folding), comparing two videos pixel by pixel misses things.
`teach` learns the task from a few good runs (4–6; the training demos of a LeRobot dataset work), and `check`
then tests any new rollout against what good runs achieve: no VLM, no per-task rules, no word lists, **100% Apache-2.0**.

```bash
# 1) Teach once from good runs (writes my_task.teach + visual summary my_task.teach.html)
rollout-diff teach good_runs/ --out my_task.teach

# 2) Check any run, folder, or LeRobot dataset -> PASS / FAIL verdict + synced video HTML reports
rollout-diff check my_task.teach eval_runs/ --out check.html --json check.json

# Optional: add per-object SAM 2.1 tracking (--objects) to catch wrong-bin swaps, still-held, tipped, or dropped items
rollout-diff teach good_runs/ --objects --out my_task.teach
rollout-diff check my_task.teach eval_runs/ --objects --out check.html
```

It learns **task regions** (places that change in most good runs), the **normal end state** around every spot (with automatic within-frame background matching for cross-session lighting shifts), **two-scale region arrangement** (`4×4` spatial layout + `1×1` order-invariant content so random bin-pile orders don't false-alarm), and **which items belong in which region**; every threshold is calibrated leave-one-out over the good runs. With 4+ good runs it also learns normal active time (`SLOWER` / `FASTER`, `SLOW STEP`) and mid-run look (`UNUSUAL`).

A check cleanly separates **failure claims** (red `FAIL`, exit code 1) from **differences** (amber info, `PASS`):

| Failure claim | Meaning |
| :--- | :--- |
| `UNEXPECTED` | something unexpected remains at the end outside the task regions (unchanged from start or appeared mid-run) |
| `INCOMPLETE` | a visible task region changed much less from start to end than in every good run *(demoted to amber `ALREADY DONE` if the run started already in the goal state)* |
| `WRONG TARGET` | an item ended in the wrong task region (looks like what good runs leave in another region, or tracked there with `--objects`) |
| `WRONG STATE` | a spot inside a task region looks unlike every good run's end (wrong pose, state, or shape) |
| `WRONG LAYOUT` | a task region's overall end arrangement or order-invariant content is unlike every good run's |
| `NOT PLACED` · `DROPPED` · `STILL HELD` · `WRONG POSE` · `NOT MOVED` · `EXTRA` | optional per-object SAM 2.1 tracking claims (`--objects`); mild shifts and slight tilts report as amber `SLIGHT SHIFT` / `POSE DIFF` differences instead of failing |

### 9-task benchmark (100% Apache-2.0, no custom weights)

Scored with **one single setting across all 9 tasks** (`experiments/check_eval.py`, measured on an NVIDIA L4 GPU; 7 main tasks + 2 unseen blind LeRobot datasets `blind_kapla` & `blind_glasses`, zero tuning on blind tasks):

| Task | Fails caught | Unseen good false alarms | Labelled faults localized | False failure claims | Speed (`s / video`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dish tidy-up (`BotFails`) | **10 / 10** | **0 / 5** | **9 / 10** | 3 | 11.3 s |
| Set the table (`BotFails`) | **7 / 9** | **0 / 5** | **9 / 14** | 1 | 6.9 s |
| Fruit & veg sorting *(dev)* | **12 / 15** | **0 / 5** | **17 / 28** | 1 | 6.7 s |
| Groceries sorting *(dev)* | **4 / 5** | **0 / 5** | **6 / 8** | 1 | 9.8 s |
| Spinning table *(dev)* | **3 / 3** | **0 / 2** | **4 / 4** | **0** | 5.2 s |
| Stacking cups (ACT + Diffusion) | **11 / 13** | 1 / 12 | — | 1 | 5.3 s |
| Industrial screws sorting | **7 / 10** | 2 / 2 | 5 / 9 | 5 | 8.4 s |
| **Main 7 total** | **54 / 65 (83.1%)** | **3 / 36 (8.3%)** | **50 / 73 (68.5%)** | **12** | **7.7 s avg** |
| **Blind: Kapla tower** *(unseen)* | **6 / 7** | **0 / 4** | — | **0** | 9.8 s |
| **Blind: Piling glasses** *(unseen)* | **7 / 8** | **0 / 6** | — | **0** | 4.4 s |
| **Blind 2 total** | **13 / 15 (86.7%)** | **0 / 10 (0.0%)** | — | **0** | **7.1 s avg** |

* **Zero false alarms on 7 of 9 tasks** (including **`0 / 10`** across both unseen blind tasks) with **no custom weights** and **no VLM** (`22m 34s` total across all 9 tasks on L4).
* **Optional `--objects` mode (SAM 2.1 object tracking, all 9 tasks on L4):** lifts recall to **`58 / 65 (89.2%)`** main fails (`cups` `13/13`, `veg` `14/15`, `53 / 73` faults) and **`14 / 15 (93.3%)`** blind fails (`blind_glasses` `8/8`, `1 / 10` blind FP) in `1h 33m 10s` (~31 s/video), at the cost of higher good-run false alarms on cluttered dual-arm scenes (`12 / 36` main FP, driven by `dish` `4/5` and `groceries` `3/5`). Use **default mode** for fast, low-FP CI gating and **`--objects`** when investigating subtle `STILL HELD`, `WRONG TARGET`, or `DROPPED` failures.
* Still weak on tiny sub-patch objects like 10 px silver screws (`--small-parts` helps on plain backgrounds) and closely adjacent same-silhouette swaps. Tried and switched off after scoring: monocular depth (Depth Anything V2 Small) flagged 16 / 22 good runs.

## How it works

```text
                ┌─ timing ─ DINOv2 fingerprint per frame ─► dynamic time warping ─► slower · faster · skipped · ends early
 run A, run B ──┤
                └─ world ── robot cut out per frame (Grounding DINO + SAM 2.1)
                            ─► a start and an end picture of the world without the robot, per run
                            ─► what changed in each run (DINOv2 features + colour, shadows damped)
                            ─► A's changes paired one to one with B's (look, size, surroundings, position)
                            ─► missing · extra · wrong place · same result (shifted)
                            ─► objects that left their spot followed with SAM 2.1 video ─► lost from view at t
```

1. **Robot cut-out.** Grounding DINO finds "robot arm / gripper", SAM 2.1 cuts it out; pieces that stay still and look like the empty scene (a tray, a bin) are given back to the world. Spots the robot covers all the time are marked "not comparable".
2. **Start and end picture.** Per pixel, the earliest and the latest view without the robot. Light and white-balance drift between start and end is cancelled.
3. **What changed.** Start vs end picture on a 32 × 32 grid, with DINOv2 features and colour; soft shadows and faint marks near the robot are damped. Each connected group of changed cells is one change, labelled appeared, vanished or altered.
4. **Pairing.** A's changes and B's changes are paired one to one (Hungarian matching) by how they look before and after, their size, the surface around them and their position. Paired and close: same result. Paired but on another surface: wrong place. Left over in A: missing. Left over in B: extra.
5. **When.** Each item gets the moment it starts (where the picture starts to change), and objects that leave their spot are followed with SAM 2.1 video: "lost from view at 5.7 s" when B loses it clearly earlier than A does.
6. **Timing** (from version 0.1): DINOv2 fingerprints per frame, still frames trimmed, then banded dynamic time warping; one moment of A matched to many of B is slower, the reverse faster or skipped.

## How well it works

All numbers are measured with one setting for every job (no tuning per job). "Thresholds set here" means the rules were adjusted while looking at these runs, so they are not an unseen test.

| Setup | Failures with a visible result caught | Good runs with something reported |
| :--- | :---: | :---: |
| Spinning table, pick the block into the basket (thresholds set here) | **3 of 3** | **0 of 14** |
| Pouring coffee, [BotFails](https://huggingface.co/datasets/kantine/BotFails) (thresholds set here) | **15 of 15** | 3 of 13 (2 of 13 with 3 good runs) |
| Changed scene in a fixed cell: extra object, moved tray (unseen) | **20 of 20** | – |
| Lego, busybox switch, buttons (unseen, good runs) | – | **0 of 23** |
| Household and tabletop data, a different layout in every run: ViFailback, MolmoAct, SO-101 (unseen, 3 good runs) | about 85 of 100 | about half |

**Read it like this:** rollout-diff works well where the setup is the same in every run, as in a robot cell, and it is a useful regression check there. When every good run starts with a different layout, two good runs really do differ, and it reports those differences; give it more good runs (`--also`) so normal variation is covered. Failures that leave nothing behind in the world (a button pressed at the wrong time) need joint data (`observation.state`) or show up only in timing.

### Same-scene spatial + object diff benchmark (with robot cut-out)

We also scored **where and when** every individual difference is reported (exact box + time match) across 9 fixed-layout tasks (BotFails fixed cells, spinning table, busybox 20k vs 10k), reporting both **real differences found** and **false items shown**:

**1. 62 same-scene pairs (20 planted + 22 real diffs = 50 ground-truth differences, plus 20 quiet good-vs-good pairs; *thresholds tuned here*):**

| Mode | Real diffs found (right place & time) | False items (all 62 pairs) | Quiet items (20 pairs) | Quiet pairs flagged |
| :--- | :---: | :---: | :---: | :---: |
| Plain spatial diff (no arm cut-out) | 38 / 50 (76.0 %) | 175 | 61 | 16 / 20 |
| Plain spatial diff + robot cut-out (baseline) | 35 / 50 (70.0 %) | 33 | 7 | 3 / 20 |
| + onset-split end spots, 32 × 32 `OBJECT DIFF`, `ARM DIFF` & false-item cuts | **41 / 50 (82.0 %)** | **16 (−51.5 %)** | **5** | **3 / 20** (`0 / 17` outside dish/busybox) |

**2. Strictly blind held-out check — 41 brand-new unseen pairs (0 episode overlap, fixed seed, 10 planted + 16 real diffs = 30 ground-truth differences, plus 15 quiet pairs; *zero tuning*):**

| Frozen version | Real diffs found | False items (all 41 pairs) | Quiet items (15 pairs) | Quiet pairs flagged |
| :--- | :---: | :---: | :---: | :---: |
| Previous baseline (before false-item cuts & object channel) | 20 / 30 (66.7 %) | 33 | 7 | 5 / 15 |
| False-item cuts only (open-end check, overlap & flicker merge, speck filter) | **20 / 30 (66.7 %)** | **28 (−15 %)** | **6** | **4 / 15** |
| False-item cuts + 32 × 32 `OBJECT DIFF` (default) | **20 / 30 (66.7 %)** | **29 (−12 %)** | **6** | **4 / 15** (`0` extra quiet false items) |
| + experimental video-only visual `ARM DIFF` (`--arm-diff`) | 20 / 30 (66.7 %) | 35 (+2) | 10 | 6 / 15 |

* **What held blind:** the false-item cuts genuinely cut blind false alarms (−15 %) without losing hits, and the 32 × 32 `OBJECT DIFF` channel added **0 extra false alarms** across all 15 unseen quiet pairs while catching a spilled-grounds failure missed by the 16 × 16 baseline.
* **What did not hold blind:** video-only `ARM DIFF` caught `0 / 4` blind arm differences while adding `+6` false items (`+4` on quiet runs where normal episodes park the arm differently; across all 10 BotFails `buttons` failures video-only it scored `2 / 10` caught vs `3 / 14` good runs flagged). It is therefore **off by default** (`--arm-diff` to opt in); joint-state `ARM DIFF` still runs automatically whenever LeRobot `observation.state` data is present.

<details>
<summary><b>Timing results (from version 0.1)</b></summary>

**1. Human-driven robot** — `lerobot/svla_so101_pickplace`, 50 runs of "put the lego brick into the box", side camera.

| Test | Result |
| :--- | :--- |
| Edited copies of a run (slowed, part replayed, stopped at 60 %) | SLOWER, EXTRA and ENDS EARLY found at the right second (easy: exact copies) |
| Per-step timing: 39 good runs to learn, 10 unseen good runs spread over the session | **0 of 10** false alarms |
| Same 10 runs with a smooth slowdown planted in the middle | **+2 s: 10 of 10**, always at the right place · +1 s: 3 of 10 · +0.5 s and +0.3 s: 0 of 10 |
| `rollout-diff calibrate` on the 39 runs, then the 10 unseen runs | 9 of 10 PASS (the 10th: one 3 s step took 3.7 s, normally 2.9 ± 0.15 s) |

A person's timing varies by about ±0.15 s per second of task, and some good runs hesitate for up to a second, so slowdowns under about 1 s are inside normal behaviour here.

**2. Real AI-policy runs** — `villekuosmanen/eval_busybox_left_toggle_up_smolvla_*`, SmolVLA at checkpoint 10 000 and 20 000, "turn the left toggle switch up", 58 runs, top camera.

* The global fingerprint failed in this view (the busybox fills the picture) — the residual fingerprint (`--fp residual`) fixed it.
* It finds retries: fastest vs longest run → "+20 s extra at the switch", confirmed on the frames.
* Checkpoint 10 000 vs 20 000: median run 13.7 s vs 11.6 s, runs with ≥ 1 s of retries 45 % vs 38 %; the recording session mattered more than the checkpoint.

**3. A harder setup** — `anuma/so101_tray_red`, 50 human runs, fixed overhead camera; the cube starts at a different place in every run.

| Test | Global fingerprint | Residual fingerprint |
| :--- | :---: | :---: |
| Unseen good runs flagged | 5 of 25 | 4 of 25 |
| Planted +1 / +2 / +3 s slowdown caught | 8 / 13 / 17 of 25 | 8 / 11 / 16 of 25 |
| … at the right place | 2 / 6 / 8 | **6 / 10 / 15** |

**4. Real failures on plain mp4 files** — `ewinchell07/so101-spinning-table-*`, 25 successes and 3 real failures, head camera. Timing alone catches 2 of 3 failures (one skips the carry, one is slow at the grasp) and flags 3 of 12 unseen successes; the run that knocks the block off the table moves normally and is only caught by looking at the world (`--world-diff`, or `--object cube --target basket`).

**5. Object check** (`--object cube --target basket`): Grounding DINO finds the named object and checks where it ends. Spinning table: 0 of 24 good runs flagged, 3 of 3 failures caught; tray: 0 of 10 good runs and 0 of 10 changed scenes flagged with `--target`.

| | |
| :---: | :---: |
| ![Spinning table: cube dropped at 5.6 s and run ends 8.5 s early](docs/v1_spin_ends_early.gif) | ![Blind ACT piling glasses: knocked cup and slow step](docs/v1_glasses_unexpected.gif) |
| **Timing + object check (v1.0.0):** `+4.0 s MORE TIME`, `ENDS EARLY` (8.5 s not done), `DROPPED` at 5.6 s &amp; `INCOMPLETE` | **Timing + end-state check (v1.0.0):** `SLOW STEP` (+4.3 s slower), `UNEXPECTED` &amp; `NOT PLACED` on unseen blind ACT rollout |

</details>

## Options

| Option | What it does |
| :--- | :--- |
| `teach GOOD… --out task.teach [--objects]` | learn task regions, normal end state, timing, and (with `--objects`) SAM 2.1 object trajectories from 4+ good runs |
| `check task.teach RUNS… --out check.html [--objects] [--small-parts]` | check any run, folder, or LeRobot dataset against a taught model with PASS / FAIL verdicts, synced video reports, and `--json` |
| `--world-diff` | compare what two runs changed in the world (needs `pip install "rollout-diff[world]"`) |
| `--channels` | enable 32 × 32 robot-free `OBJECT DIFF` and LeRobot joint-state `ARM DIFF` (disable with `--no-channels`) |
| `--track` | enrich `OBJECT DIFF` items with **LocoTrack-S** (Apache-2.0, 33 MB) point trajectories & HTML motion arrows (`pip install "rollout-diff[track]"`) |
| `--arm-diff` | opt into experimental video-only visual `ARM DIFF` (for arm-only tasks without joint data) |
| `--also GOOD …` | more good runs: suppresses normal variation, prevents start-shift cancellation on cleared tables, and enables safe stuck-arm home-pose consensus (`--world-diff`, `--channels`) |
| `--cam NAME` | camera of a LeRobot dataset (`side`, `top`, …) |
| `--fp global\|residual` | timing fingerprint; `residual` when the robot is small in the picture |
| `--min SECONDS` | hide timing items shorter than this (default 1 s) |
| `--object NAME --target NAME` | name the object and where it should end (Grounding DINO) |
| `calibrate … --out floor.json`, then `--floor floor.json` | learn how long every step normally takes from good runs; then a PASS / FAIL verdict and exit code for automatic tests |
| `batch A B --out dir/ [--episodes 0-9 --markdown pr.md]` | compare a whole folder or LeRobot dataset at once and write an interactive checkpoint `index.html` dashboard (with a plain-words conclusion) + PR-ready Markdown table + `summary.json`; `--pair start` pairs runs by start scene, `--floor floor.json` adds the learnt step-timing PASS/FAIL, `--reports diff` writes episode reports only where something differs |
| `--out report.html`, `--video diff.mp4\|.gif`, `--json diff.json` | interactive HTML report, shareable synced side-by-side clip, machine-readable items |

By default pairwise diff only **lists differences**. A PASS / FAIL verdict and exit code come with `check`, `--floor`, or `--object`.

## Limits

* **One fixed camera.** Wrist and other moving cameras are detected and refused ("moving camera").
* **Different layouts in every run** (household data) produce many real but harmless differences; use several good runs.
* **Nothing left behind, nothing to see:** without recorded joint angles (`observation.state`), small ~3 cm arm-only mistakes (e.g. pressing the wrong adjacent button) sit inside spatial tolerance and are only caught reliably with joint data or timing.
* **Objects inside the gripper or transparent on busy backgrounds:** cutting out the robot also hides tiny objects held inside the hand (such as screws), and clear glass against patterned wood can fall below threshold.
* **The robot cut-out can miss parts** of a dark arm on a dark table or a white arm on a white wall; the leftovers can show up as small extra changes.
* About 10–35 s per comparison on a laptop GPU (RTX 3070 laptop): most of it is the robot cut-out, and following objects that left their spot adds up to 20 s.

## Roadmap

- [x] Timing diff, calibration, object check, HTML report (0.1)
- [x] World diff: robot cut-out, start / end pictures, one-to-one pairing, following objects that leave their spot (0.2)
- [x] Multi-spot onset-split `END DIFF`, 32 × 32 `OBJECT DIFF` channel, LeRobot joint-state `ARM DIFF`, false-item cuts & blind same-scene benchmark (0.2.1)
- [x] One-command Hugging Face Hub LeRobot support (v2.x & v3.0), automatic start-scene warning, PyPI / CI / Colab notebook & Gradio Space app (0.3.0)
- [x] Batch checkpoint dashboard (`rollout-diff batch` → `index.html`, PR-ready `summary.md`, `summary.json`) and LocoTrack-S Apache-2.0 object tracking (`--track`)
- [x] **`teach` / `check` v1.0.0**: task-agnostic end-state checks, two-scale layout verification, cross-session lighting self-background matching, `ALREADY DONE` detection, and ROI-aware SAM 2.1 object tracking (`--objects`) — benchmarked across 9 tasks (including 2 unseen blind datasets with 0% false alarms)

## Repository

```text
rollout_diff/          the package
  teach.py             teach-once / check-every-run end-state, timing, layout, and lighting engine
  objlog.py            ROI-aware SAM 2.1 per-object trajectory tracking & failure checks (--objects)
  robot_mask.py        built-in Apache-2.0 Grounding DINO + SAM 2.1 robot-arm cut-out
  core.py              reading runs, fingerprints, dynamic time warping, onset-split spatial diff, start-scene check, calibration
  hub.py               local and Hugging Face Hub LeRobot episode loader (v2.x and v3.0, selective download)
  object_diff.py       32 × 32 robot-free start/end object-level diff (OBJECT DIFF) and channel merge
  arm_diff.py          arm path diff (ARM DIFF: LeRobot joint states, multi-ref stuck-arm check, or opt-in visual fallback)
  point_diff.py        LocoTrack-S (Apache-2.0) object trajectory tracking and HTML motion-arrow overlay (--track)
  batch.py             batch checkpoint comparison, interactive index.html dashboard, and PR Markdown summary
  export.py            shareable synced side-by-side diff video (.mp4) and animated GIF (.gif) export
  _locotrack/          vendored Apache-2.0 PyTorch LocoTrack model (Cho et al., ECCV 2024)
  world/               the world diff: models, plates (robot cut-out, start / end pictures),
                       changes, match (one-to-one pairing), compare, track (SAM 2.1, report items)
  world_diff.py        the world diff's public functions in one import
  objects.py           object check (--object)
  explain.py           optional local VLM explanation helper (--explain)
  report.py, cli.py    HTML report, command line
space/                 Gradio web app ready for Hugging Face Spaces (pre-computed examples + 30 s upload cap)
examples/              rollout_diff_colab.ipynb (Open in Colab) and make_demo_gif.py
tests/                 python -m pytest tests/  (fast CPU unit tests; no GPU or model download needed)
experiments/           benchmark scripts (check_eval.py, teach_eval.py, policy_compare.py, tray_eval.py)
```

## Data and licences

The animations and results use public datasets on the Hugging Face Hub:
[ewinchell07 spinning table](https://huggingface.co/ewinchell07),
[BotFails](https://huggingface.co/datasets/kantine/BotFails),
[lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace),
[villekuosmanen busybox evaluations](https://huggingface.co/villekuosmanen),
[anuma/so101_tray_red](https://huggingface.co/datasets/anuma/so101_tray_red),
[kantine/so100_kapla_tower6](https://huggingface.co/datasets/kantine/so100_kapla_tower6) &amp; [anomaly](https://huggingface.co/datasets/kantine/so100_kapla_tower6_anomaly),
[kantine/piling_glasses](https://huggingface.co/datasets/kantine/piling_glasses) &amp; [eval_act_piling_glasses](https://huggingface.co/datasets/kantine/eval_act_piling_glasses),
ViFailback, MolmoAct and so101 datasets for the unseen tests. Check each dataset's licence before reusing its videos.

Models: DINOv2, Grounding DINO tiny, SAM 2.1 small, and LocoTrack-S, all Apache-2.0.

## Citation

If you use `rollout-diff` in your research or robot evaluation pipeline:

```bibtex
@software{chouchene2026rolloutdiff,
  author  = {Chouchene, Hassen F.},
  title   = {rollout-diff: A git diff for robot runs},
  year    = {2026},
  url     = {https://github.com/HassenFChouchene/diffvid},
  license = {Apache-2.0}
}
```

**Licence:** this code is released under the [Apache License 2.0](LICENSE). Contributions are welcome (see [CONTRIBUTING.md](CONTRIBUTING.md)); by sending one, you agree that it is licensed under the same terms.
