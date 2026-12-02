# `rollout-diff` — Project Plan ("Git Diff for Robot Runs")

**Compare two videos of the same robot job and say, in plain words, what changed: where the new run is slower, does something extra, skips a step, or goes wrong.**

---

## 1. What it does (easy words)

* **Video A** = a good run (e.g. yesterday).
* **Video B** = a new run (e.g. after a software or policy update).
* `rollout-diff` lines the two videos up in time, even if one is slower, and reports every difference with **what**, **when** and **how much**.

### Easy example

A robot picks a cup and puts it in a box. Run A takes 10 s and works. Run B takes 12 s and the cup lands next to the box.

The step names are given **once**, on the good run A:

```text
A:  0–2 s approach  ·  2–3 s above cup  ·  3–5 s grasp  ·  5–8 s move  ·  8–10 s place
```

Output:

```text
rollout-diff  A.mp4  B.mp4  --steps A_steps.csv

00.0 – 02.0 s   SAME
02.0 – 04.0 s   SLOWER     +2.0 s   robot still   step "above cup"
05.0 – 05.8 s   EXTRA      +0.8 s   after "grasp" (grasped twice)
09.1 s          DIFFERENT           step "place"  change in lower-right area

Result: FAIL   (1 failure, +2.8 s cycle time)
```

Plus `report.html`: both videos side by side, **playing in sync**, with a coloured timeline. Clicking `09.1 s` jumps both videos to that moment.

---

## 2. Why it is needed (honest positioning)

* **Factory video tools exist, but closed and for people:** Drishti, DXC (known-good cycle as baseline), Roboflow cycle-time monitoring, Leela AI, Factbird VIEW. Mostly human assembly stations, paid, cloud.
* **Classic industrial robots log their own times**, so plants often use signals (iba, ABB OptiFact, controller logs), not video.
* **Research** compares a *person's* attempt with a demonstration video (Assembly101, EgoPER, EgoOops, ego–exo mistake detection 2026).
* **Robot AI papers** use DTW to line up runs inside their own evaluations, but **no installable tool was found**.
* **The gap:** an **open, offline tool for robot AI runs** (policy v1 vs v2, LeRobot videos). Learned policies never run exactly the same way twice, so their logs are hard to compare, which makes video useful.

This is a portfolio project for robot-AI roles, not a business: the factory version is already sold.

---

## 3. How it works

**DTW = Dynamic Time Warping.** It stretches or squeezes time so two recordings of the same thing line up, like matching two people singing the same song at different speeds. "Dynamic" means it uses dynamic programming: the best match is built step by step from smaller best matches. Invented in the 1970s for speech recognition.

```text
  A.mp4                     B.mp4
    │                         │
    ▼                         ▼
 [1] read frames, make them small (OpenCV), same fps
    │                         │
    ▼                         ▼
 [2] fingerprint per frame: DINOv2-small global token + patch tokens,
     both from one forward pass (v4: fine-tuned for alignment;
     plain downscaled pixels as a fallback)
    └────────────┬────────────┘
                 ▼
 [3] trim idle "robot still" frames at the start and the end
                 ▼
 [4] banded, open-end DTW: pair every moment of B with the best moment of A
     • the band follows the length ratio of A and B and limits how far
       time may stretch, so a real failure cannot be hidden by warping
     • open end: B may stop early; the rest of A then becomes MISSING
                 ▼
 [5] label each stretch of the path (table below)
                 ▼
 [6] report.html + diff.json + exit code (0 PASS / 1 FAIL)
```

### How the labels are made (no LLM)

Two questions decide every label:

1. **Time match:** one A moment ↔ one B moment, or one ↔ many?
2. **Pictures:** do the matched frames look alike?

| Time match | Look alike? | Label |
| :--- | :--- | :--- |
| 1 A ↔ 1 B | yes | SAME |
| 1 A ↔ 1 B | **no** | **DIFFERENT** (plus a box where the picture changed) |
| 1 A ↔ many B | yes | **SLOWER** (+ "robot still" if the B frames barely change) |
| 1 A ↔ many B | **no** | **EXTRA** (B does something new, e.g. grasps twice) |
| many A ↔ 1 B | yes | FASTER |
| many A ↔ 1 B | **no** | **MISSING** (B skipped a step) |

* **Step names** come from the good run A (a small CSV, given once) and pass to B through the alignment.
* **Optional:** if the robot logs its gripper (open/closed), steps can be named automatically ("grasp", "release").
* **Thresholds are measured, not guessed:** run the tool on several **good runs** of the same job; anything inside their normal spread counts as SAME. Real robots never repeat perfectly, so this noise floor matters.
* **Fail on local severity, not total area:** a small but important change (an object in the wrong place) must fail even if it covers 1 % of the image. Masks can hide areas that always change (clocks, people walking by).

### Start, end and length

* **Late start:** standard DTW forces the first frames and the last frames of A and B to match. Idle "robot still" frames at the start or end are trimmed first, so a late start does not bend the whole path.
* **Early abort:** if B stops halfway (a fault), trimming does not help. Open-end DTW lets the path end anywhere, and the report says `MISSING from step "place" on` instead of squeezing the rest of A into B's last frames.
* **Very different lengths:** the band is placed around the slanted diagonal (length of B ÷ length of A), otherwise the right path falls outside the band.

### Optional AI note (`--ai`, off by default)

Only for a free sentence like *"the cup is next to the box"*: the two frames of a DIFFERENT hunk go to a vision model (local or API). Its sentence is shown as a **note**. It never decides PASS/FAIL, and all numbers come from the code (vision models are poor at measuring pixels or millimetres).

---

## 4. CLI

```bash
pip install rollout-diff        # check the name is free on PyPI first

# report for two runs
rollout-diff good.mp4 new.mp4 --steps good_steps.csv --out report.html

# learn the noise floor from several good runs, then gate a new run
rollout-diff calibrate good_*.mp4 --out floor.json
rollout-diff good.mp4 new.mp4 --floor floor.json --json diff.json   # exit 0 / 1

# optional plain-language notes
rollout-diff good.mp4 new.mp4 --ai ollama:qwen2.5vl
```

---

## 5. Repository (keep it small)

```text
rollout-diff/
├── README.md               # 10-second GIF of the synced report, quickstart, honest limits
├── pyproject.toml          # CLI entry point, MIT licence
├── rollout_diff/
│   ├── video.py            # read + downscale frames, fixed fps (OpenCV)
│   ├── align.py            # fingerprints + banded DTW
│   ├── hunks.py            # labels, "robot still", step names, noise floor (v2: patch-level compare)
│   ├── objects.py          # v3: SAM 3 on hunk frames, mask rules, automatic step names
│   ├── report.py           # report.html (synced players + timeline) + diff.json
│   └── cli.py
├── train/
│   └── align_tcc.py        # v4: fine-tune DINOv2 with Temporal Cycle Consistency
├── examples/
│   └── isaac_variants.py   # one good run + runs with injected faults
└── tests/
    └── test_hunks.py       # short synthetic sequences with known answers
```

---

## 6. How it is tested (no real robot needed)

1. **First: public LeRobot episodes** (real robot videos of one task)
   * **Good vs good:** different successful episodes of the same task show the robot's natural variation. They must PASS. This is the honest false-alarm test.
   * **Edited faults as unit tests,** a few lines of Python with free ground truth: repeat frames → SLOWER, cut a slice → MISSING, loop a grasp → EXTRA, take the ending from another episode → DIFFERENT.
   * **Caveat:** these edits are too easy (exact copied frames, jump cuts that real faults do not have). Use them as sanity checks, not as headline numbers.
   * Check each dataset's licence before publishing results on it.
2. **Then: Isaac Sim** (Franka or UR) for realistic faults. Record 10 good runs of one pick-and-place, then broken runs on purpose:
   * one motion really slowed by 1 s (smooth slow motion, not frozen frames) → expect SLOWER
   * a second grasp → expect EXTRA
   * one step skipped → expect MISSING
   * object dropped at the end → expect DIFFERENT
   * robot stops halfway → expect MISSING for the rest
3. Because the faults were made on purpose, the right answers are known. Report:
   * **found / missed** per fault type, and **false alarms** between good runs
   * **timing error** of each hunk in seconds
   * **runtime** for a 30 s video pair

---

## 7. Four versions

Each version fixes one weakness of the one before. **Rule:** after every version, rerun the Isaac test set and add one row to the results table. Keep a version only if its row is better.

### v1 — Core tool

DINOv2-small fingerprint per frame + banded DTW + the six labels + "robot still" + step names from a CSV + noise floor from good runs + HTML report + CLI.

* **Core:** `video.py`, `align.py` (trim idle start/end, banded open-end DTW), tests on synthetic sequences
* **Labels:** `hunks.py`: the six labels, "robot still", step names, noise floor
* **Ground truth:** LeRobot good-vs-good episodes + edited faults first; Isaac Sim realistic faults after
* **Report & CLI:** `report.html` (synced players, timeline), `diff.json`, exit codes; LeRobot demo
* **Release prep:** README with GIF and honest limits

### v2 — Patch-level comparison (built together with v1)

* DINOv2 returns the global token **and** the patch tokens in **one forward pass**, so keep the patch tokens from the start: no extra GPU time, small storage (at 224 px input: 256 tokens × 384 numbers per frame).
* Compare matched frames **patch by patch** (each patch covers 14 × 14 px) instead of raw pixels.
* **Why:** flickering light and video compression stop causing false alarms; a moved object still shows as DIFFERENT.
* **Camera bumps:** compare each patch of B with the best-matching patch in a **small neighbourhood** of A, not only the patch at the same place, so a slightly moved camera does not cause false alarms.
* Keep the pixel check as a backup: semantic features can miss very small shifts (a cup 1 cm to the side).
* **Measure:** keep "global only" and "with patches" as two rows of the results table.

**→ First public release: v1 + v2 together.**

### v3 — Object facts with SAM 3

* SAM 3 with text prompts (`"cup"`, `"box"`, `"gripper"`), **only on hunk frames**: about 0.6–1.6 s per image on an RTX 3070, too slow for every frame.
* **Mask rules give facts, no LLM:** is the cup inside the box? Does the gripper touch the cup?
* **Automatic step names:** gripper touches the object = "grasp", separates = "release". The hand-made step CSV becomes optional.
* Example: `09.1 s  DIFFERENT  "cup" not inside "box"`.
* Check SAM 3's licence before publishing; never redistribute its weights.

### v4 — Trained alignment: the "trained AI" headline

* Fine-tune DINOv2 with **Temporal Cycle Consistency (TCC)** on many good **simulated** runs with varied light, background and camera pose. No labels needed.
* **Goal:** the same moment of the task gets the same fingerprint in every run, even when light or camera change.
* **Headline if it works:** *"trained on simulated runs, works on real videos"* (tested on LeRobot episodes).
* If it does not beat plain DINOv2, report that honestly; v1–v3 still stand.

### Only if needed

* Clip fingerprints from a video transformer (V-JEPA 2, VideoMAE) if a robot passing the same pose twice (out and back) confuses the alignment. Check licences: some weights are non-commercial.
* `--ai` notes, joint/gripper signals as a second input, multi-camera runs.

### Results table (one row per version)

| Version | Found | Missed | False alarms (good vs good) | Seconds per 30 s pair |
| :--- | :---: | :---: | :---: | :---: |
| v1 DINOv2 global | – | – | – | – |
| v2 + patch compare | – | – | – | – |
| v3 + SAM 3 objects | – | – | – | – |
| v4 + trained alignment | – | – | – | – |

---

## 8. Risks

* **Hardest parts:** building the Isaac scene and many varied runs for v4, SAM 3 speed, and v4 not beating plain DINOv2. Starting with LeRobot episodes keeps the Isaac scene from blocking v1 + v2.
* **Release v1 + v2 first:** a working public tool is more useful than a perfect one later.

---

## 9. Rules

* Public data with a known licence only; record the licence of every dataset used.

---

## 10. Status of the spike (steps 2–4)

**Folder:** `spike_align.py` (the test script), `data/svla_so101_pickplace/` (LeRobot, Apache-2.0: 50 episodes of "pink lego brick into the transparent box", side camera, AV1 640 × 480 at 30 fps; OpenCV 4.10 decodes AV1), `out/*.png` (distance table + DTW path), `.venv/`.

**Environment:** `.venv` made with `--system-site-packages` on Python 3.12 (torch 2.10 + CUDA, OpenCV, NumPy 1.26, matplotlib, pandas reused). Only `pyarrow<20` installed: pyarrow 20+ needs NumPy 2, and NumPy must stay 1.26 for other tools on this machine. DTW is written by hand (the common `dtw-python` package is GPL, which does not fit an MIT project). DINOv2-small comes from `torch.hub` (Apache-2.0).

**Run:**

```bash
.venv/Scripts/python.exe spike_align.py --selftest
.venv/Scripts/python.exe spike_align.py --ep 0 --ep-b 1        # good vs good
.venv/Scripts/python.exe spike_align.py --ep 0 --fault slow    # also: loop, abort
```

**Results** (10 fps, DINOv2-small global token, cosine distance, band 10 % around the slanted diagonal, open end):

| Test | What the tool reported | Note |
| :--- | :--- | :--- |
| Self-test (synthetic) | SLOWER, EXTRA, MISSING (early end), SAME | all asserts pass |
| Episode 0, frames 40–60 shown 3× | SLOWER, A frames 40–60, +4.2 s | exact copies, cost 0: too easy |
| Episode 0, frames 40–60 replayed twice more | EXTRA at A frame 50, +4.2 s | |
| Episode 0, robot stops at 60 % | MISSING, A frames 60–100, +4.1 s | open end works |
| Episode 0 vs episode 1 (good vs good) | 11 small SLOWER/FASTER stretches, 0.1–1.0 s each | episode 1 is 1.2 s shorter: natural variation |

**What we learned:**

1. Alignment works on real robot video, and edited faults are found exactly where they were made (as expected, they are easy).
2. **Good vs good gives many tiny hunks.** A real robot never repeats its speed exactly, so without a noise floor these become false alarms. Needed: a minimum hunk duration, merging of neighbouring stretches, both measured on many good pairs.
3. **Same-position patch distance is high even for good runs** (median 0.71, max 0.96 on the path): the brick starts in a different place in every episode and the arm poses differ. A patch-based DIFFERENT would fire all the time. Needed: neighbourhood search plus a per-patch noise floor, and for datasets like this, object facts (v3) matter more than pixels.
4. One FASTER +1.0 s right at the start: probably different idle time before the robot moves. Needed: idle trimming at start and end.

**Next steps:**

1. Good vs good over many pairs (e.g. 10 episodes → 45 pairs): distributions of hunk durations, path cost and patch distance → the noise floor.
2. Minimum hunk duration + merging; idle trimming at start and end.
3. Patch neighbourhood search; measure again on good vs good.
4. Then the label rules on top of the floor, then `report.html` and the CLI.

### Update: noise floor and idle trimming

`noise_floor.py` runs DTW on all 45 pairs of episodes 0–9 (all good runs). Every hunk it finds is a false alarm, so these numbers are the noise floor. `trim_idle()` in `spike_align.py` cuts the still frames at the start and end first (a frame is still when its fingerprint changes less than 0.02 from the previous frame; measured: still 0.006–0.017, moving 0.025–0.15).

| Good vs good, 45 pairs | Without trimming | With trimming |
| :--- | :---: | :---: |
| Longest single stretch | 2.3 s | 1.3 s |
| Stretch duration p99 | 2.0 s | 0.76 s |
| Total stretch per pair (max) | 4.0 s | 2.7 s |
| False MISSING (open end stopped early) | 12 of 45 | 3 of 45 |
| Path cost p99 ("looks alike" level) | 0.20 | 0.22 |
| Same-position patch distance, median | 0.69 | 0.73 |

* Episode 0 starts with 3.1 s of a still robot; whole episodes are 6.1–10.1 s long, but their moving parts only 5.0–7.1 s.
* The edited faults are still found with trimming, and reported in frame numbers of the untrimmed video: SLOWER 4.0–6.0 s (+4.2 s), EXTRA at 5.0 s (+4.2 s), MISSING 6.0–9.3 s after an abort (the still end of A is not counted as missing).

**What this means:**

1. A single global minimum hunk duration would have to be about 1.5 s to give no timing false alarms here, so smaller real slowdowns would be missed. Better: a **per-step noise floor**. Align several good runs to one reference run, learn how long each step normally takes, and flag a step of B only when it is outside that band (the `calibrate` command of the CLI).
2. 3 of 45 false MISSING remain: the open end still stops early in a few pairs. Next: allow an early end only when the rest of A is clearly long and moving.
3. Same-position patch distance stays unusable for DIFFERENT on this dataset (the brick starts somewhere else in every episode).

**Next steps (updated):**

1. Per-step noise floor from good runs (replaces the global minimum duration).
2. Stricter open-end rule; measure false MISSING again (target 0 of 45).
3. Patch neighbourhood search, or object facts (v3) for datasets where objects move between runs.
4. Then the labels on top of the floor, then `report.html` and the CLI.

### Update: stricter early end and per-step noise floor

**Stricter early end** (`dtw(..., margin=0.15)` in `spike_align.py`): the path may stop before A's end only when that is more than 15 % cheaper per step than the full end. False MISSING between good runs: **3 of 45 → 0 of 45**; the real abort is still found (MISSING 6.0–9.3 s).

**Per-step noise floor** (`step_floor.py`): one reference run (episode 17, the median length), every other run aligned to it, and for every 1 s window of the reference: how long the run needed. Good episodes 0–19 give the normal band per window (median and robust spread) and the alarm threshold (leave-one-out on these runs only). Unseen good episodes 20–29 are the test; the same episodes with a smooth slowdown added in the middle (a 1.5 s piece stretched) must be caught.

* Normal timing noise: ±0.15 s per 1 s window (widest ±0.30 s). The spread is never set below one frame (0.1 s at 10 fps), the timing resolution; this lowered the threshold from z 8.8 to 4.9.

| Slowdown added | Caught | At the right place |
| :--- | :---: | :---: |
| +2.0 s | 10 of 10 | 8 of 10 |
| +1.0 s | 7 of 10 | 5 of 10 |
| +0.5 s | 3 of 10 | 2 of 10 |
| +0.3 s | 2 of 10 | 1 of 10 |

* Unseen good runs flagged SLOWER: 2 of 10 (episodes 22 and 28). Episode 22 was checked on the frames (`out/ep22_vs_ref17_window.png`): the gripper really hovers over the brick about 0.8 s longer before grasping. It is a correct observation inside a successful run, so the "false alarm" is a tolerance question, not a tool error.
* Below about 1 s the planted slowdowns are not really found: the few hits are at other places with about +0.9 s, i.e. natural hesitations. **For this learned policy, slowdowns under about 1 s are inside its normal behaviour.** That band itself is useful output ("how much does this policy normally vary, and where").

**Next steps (updated):**

1. Windows of several sizes (1, 2, 3 s) to catch gentle, longer slowdowns; try 30 fps for finer timing.
2. More calibration runs (40 of the 50 episodes) for a tighter band.
3. Put the band into the report: "this step took 1.7 s, normally 1.0 ± 0.15 s".
4. Then `report.html` and the CLI (`calibrate`, `diff`).

### Update: fair split, drift, window sizes

`step_floor.py` options: `--split block|interleave`, `--scales 1,2,3` (window sizes in s), `--pace`, `--lenient k`, `--fps`, `--cal`. Fingerprints are cached in `data/cache/`. `trim_idle(lag=fps/10)` measures stillness over 0.1 s at any fps.

**The dataset drifts:** it is a human driving the robot (teleoperation, SO-100 follower), and the operator gets slower over the session. Median moving time per block of 10 episodes: 5.9, 5.8, 6.6, 7.3, 7.7 s. With calibration on episodes 0–39 and test on 40–49, 3–5 of 10 good test runs are flagged even with the pace removed: the late runs really behave differently. So the fair test spreads the test runs over the whole session (`--split interleave`: test = episodes 2, 7, 12 … 47).

**Best setting so far** (`--split interleave --scales 1,2,3`, 10 fps, 39 calibration runs):

| Slowdown added | Caught | At the right place |
| :--- | :---: | :---: |
| +2.0 s | 10 of 10 | 10 of 10 |
| +1.0 s | 3 of 10 | 3 of 10 |
| +0.5 s | 0 of 10 | 0 of 10 |
| +0.3 s | 0 of 10 | 0 of 10 |

* Unseen good runs flagged: **0 of 10**.
* Removing each run's pace (`--pace`) made it worse (+2 s only 3 of 10): on a 6 s run a 2 s slowdown touches most windows and is mistaken for pace. Not used.
* `--lenient 1/2` (ignore the 1–2 most hesitant good runs when setting the threshold) changes little (+1 s: 3–4 of 10): many human runs hesitate (top leave-one-out z about 14, 12, 10 vs typical 2.5).
* 30 fps not tried: the human timing noise (±0.15 s per second) is already above the 10 fps resolution (0.1 s).

**Next steps (updated):**

1. Test on real AI-policy runs instead of human teleoperation. Candidates found on Hugging Face (check each licence and that episodes are the same task): `villekuosmanen/eval_busybox_left_toggle_up_smolvla_busybox_multitask_checkpoint_*` (Apache-2.0, two checkpoints 10000 vs 20000 = policy v1 vs v2), `huihui060124/eval_act_so101_test_50grab*` (Apache-2.0), `hjkso1406/eval_smolvla-so101-4tasks-aug-v2_pick-place_30` (Apache-2.0), `robot-learning-group47/eval_1_full_prompt_smolvla_blue_v2` (Apache-2.0).
2. Put the band into the report ("this step took 1.7 s, normally 1.0 ± 0.15 s") and report drift/pace as its own line.
3. Then `report.html` and the CLI (`calibrate`, `diff`).

### Update: real AI-policy runs (SmolVLA, two checkpoints)

**Data:** `villekuosmanen/eval_busybox_left_toggle_up_smolvla_busybox_multitask_checkpoint_*` (Apache-2.0), task "turn the left toggle switch up", top camera, 20 fps, AV1. Sessions of 27 Oct in `data/bb/b0..b5` (b0–b2 checkpoint 20 000, b3–b5 checkpoint 10 000; `SOURCE.txt` in each). Run lengths 4–24 s for the same task. **No success labels**: short runs (≤ 8 s) are *assumed* clean successes.

**Code:** `episode_frames(root=, cam=)` reads any LeRobot v3 folder; `spike_align.py` has `--root/--root-b/--cam/--fp/--alike/--idle` and writes `out/<name>_hunks.png` (frames of each hunk, to check labels by eye); `policy_compare.py` compares every run to one reference run.

**What broke and what fixed it:**

1. In this top view the DINOv2 *global* token barely changes (0.004–0.01 per frame): the busybox and table dominate. Alignment collapsed (all of a 24 s run piled onto the reference's last frame) and the still-frame trimming cut real motion.
2. **New fingerprint `--fp residual`:** patch tokens minus the static scene (median patch token over the runs), pooled 2×2, flattened. Distances now span 0.06–1.5 with clear structure; motion 0.11–0.19 per frame; still threshold 0.03.
3. **"Looks alike" level recalibrated** for this fingerprint from 28 pairs of short runs: path cost p99 = 0.80.

**Results:**

* Fastest run vs longest run: B follows A for 4 s, then **EXTRA +20 s at the switch** (checked by eye: the arm keeps trying at the switch).
* All 58 runs vs reference `b1 ep7` (7.4 s):

| | Checkpoint 10 000 | Checkpoint 20 000 |
| :--- | :---: | :---: |
| Runs | 29 | 29 |
| Median length | 13.7 s | 11.6 s |
| Runs with ≥ 1 s EXTRA | 45 % | 38 % |
| Runs with ≥ 1 s SLOWER | 72 % | 66 % |

* The newer checkpoint looks slightly better, but **not convincingly with 29 runs each**. Session drift is bigger: within checkpoint 20 000 the 10:30 session has median runs of about 7.9 s, the 11:12 session about 18.8 s.
* The split between SLOWER and EXTRA is fragile near the threshold (the same 12 s at the switch read as 12.1 s SLOWER in one setting, 2.6 s SLOWER + 9.3 s EXTRA in another). The robust statement is "**+12 s spent at the switch step**".

**Design lessons:**

1. The fingerprint must ignore the static scene (residual) whenever the robot is small in the picture.
2. Lead the report with **where the extra time went (which reference step, how many seconds)**; the SLOWER/EXTRA label is secondary.
3. Comparing checkpoints needs many runs per version, runs interleaved in time (sessions drift), and ideally success labels.

**Next steps (updated):**

1. Group neighbouring SLOWER/EXTRA hunks at the same reference step into one "time spent at step" line; show the split as detail.
2. Success from video: end-state check of the switch (object facts, v3) to know which runs are good.
3. Then `report.html` and the CLI.

### Update: first usable version (package, CLI, HTML report)

The proven code now lives in a small package; the experiment scripts import from it.

```text
rollout_diff/
  core.py      read runs (video file or LeRobot folder#episode), DINOv2 fingerprints (global / residual),
               idle trimming, banded open-end DTW, labels, per-step grouping, compare()
  report.py    one-line summary per item, PASS/FAIL, single-file HTML report (frames embedded)
  cli.py       the rollout-diff command
pyproject.toml installs the command: pip install -e .   (in .venv: --no-deps, packages already there)
```

**Command:**

```bash
rollout-diff "data/bb/b1#7" "data/bb/b2#5" --cam top --fp residual --out report.html --json diff.json
rollout-diff run_a.mp4 run_b.mp4 --out report.html          # plain video files work too
```

Options: `--cam`, `--fp global|residual`, `--fps`, `--alike`, `--idle`, `--min` (hide items shorter than this, default 1 s), `--out`, `--json`. Exit code 0 = PASS, 1 = FAIL. Defaults for "looks alike" are the measured p99 levels (global 0.22, residual 0.80).

**Per-step grouping (the report's main line):** neighbouring SLOWER/EXTRA hunks become one **MORE TIME** item ("+11.9 s at A 7.0–7.4 s (B 6.7–19.0 s): 2.6 s slower, 9.3 s extra"); FASTER → LESS TIME, a skip inside → SKIPPED, B stopping early → ENDS EARLY. FAIL when any MORE TIME / SKIPPED / ENDS EARLY item is at least `--min` seconds.

**Checked on real runs:**

| Pair | Output | Verdict |
| :--- | :--- | :---: |
| Policy run that hovers at the switch (b1#7 vs b2#5) | +11.9 s at A 7.0–7.4 s: 2.6 s slower, 9.3 s extra | FAIL |
| Two good teleoperated runs (svla #0 vs #1) | no differences of 1 s or more | PASS |
| Fastest vs longest policy run (b0#5 vs b1#2) | +20.0 s at A 3.9–4.1 s: 20.0 s extra | FAIL |

**HTML report:** verdict, one clickable line per item, A and B side by side; the slider walks along the alignment so both always show the same moment; a coloured timeline marks the items; Play button; light/dark. 1–3 MB per report. Checked by a headless-browser screenshot.

**Self-test** (`python spike_align.py --selftest`) now also checks the per-step grouping.

**Next steps (updated):**

1. README for GitHub: what it does, the GIF of the report, the honest results tables, limits (no success labels yet; thresholds measured on two datasets).
2. `rollout-diff calibrate good_runs...` → measured "alike" level and per-step timing band, saved to a file and used by the diff.
3. Success from video (object facts, v3), e.g. "is the switch up at the end?".
4. Licence file (MIT planned) and first git commit, when the user decides.

### Update: third dataset (SO-101 tray, overhead camera)

**Data:** `anuma/so101_tray_red` (Apache-2.0): 50 human-teleoperated runs of "pick up the red cube and place it in the tray", fixed overhead camera, 30 fps. `anuma/fail2_so101_tray_red` / `fail3_so101_tray_red` sound like failures but are not: the red cube still ends in the tray; the scene differs (blue distractor cube, tray moved). Only 20 of fail3's 50 runs were read (its episode list is split over two files: the known reader limit). Script: `experiments/tray_eval.py`.

**Protocol:** calibrate on the even-numbered runs only (reference = median length, run 22); test on the 25 odd-numbered runs, then on the same runs with a smooth slowdown planted in the middle; then the changed-scene runs.

**Results, global fingerprint:**

| Test | Result |
| :--- | :--- |
| Unseen good runs flagged | 5 of 25 |
| Planted +1 / +2 / +3 s slowdown caught | 8 / 13 / 17 of 25 |
| … at the right place | 2 / 6 / 8 of 25 |
| Changed scenes flagged | 31 of 50 (fail2), 9 of 20 (fail3) |

Clearly weaker than on the first two datasets: many catches are not at the planted slowdown, so they come from the runs' own deviations.

**Results, residual fingerprint** (same protocol):

| Test | Global | Residual |
| :--- | :---: | :---: |
| Unseen good runs flagged | 5 of 25 | 4 of 25 |
| Planted +1 / +2 / +3 s caught | 8 / 13 / 17 | 8 / 11 / 16 |
| … at the right place | 2 / 6 / 8 | 6 / 10 / 15 |
| Changed scene flagged | 31 of 50, 9 of 20 | 20 of 50, 0 of 20 |

* The residual fingerprint is right for this overhead view: catches are almost always at the planted slowdown.
* The 4 flagged good runs (1, 11, 27, 29; 15.4–18.4 s vs median 14.4 s) are real local slowdowns of 1.2–3.4 s. Run 11 checked on the frames (`out/so101_tray_red_ep22_vs_so101_tray_red_ep11_hunks.png`): 2.4 s longer in the first reach, cube at another start position.
* Weaker than on the first dataset because the cube start position varies a lot between runs, so good runs move differently. Lesson: fits best when runs start from the same layout (a production cell); otherwise use more calibration runs or one reference per layout.

### Update: real failures on plain mp4 files (spinning table)

**Data:** `ewinchell07/so101-spinning-table-success-head-wrist` (25 successes) and `ewinchell07/so101-spinning-table-failures` (3 real failures), Apache-2.0, head camera, same setup. The larger `-success-head` set (63 runs) was filmed in a different setup (other camera pose and table), so it cannot be compared with the failures.

**How:** runs exported as plain mp4 (`experiments/export_mp4.py`), then only the `rollout-diff` command (`experiments/spin_eval.sh`): calibrate on the 13 even-numbered successes (reference ok_20, median length), diff the 12 odd-numbered successes and the 3 failures.

| Test | Global | Residual |
| :--- | :---: | :---: |
| Unseen successes flagged | 3 of 12 | 4 of 12 |
| Real failures caught | 2 of 3 | 0 of 3 |

* Caught: fail_01 "SKIPPED: B skips A 6.1–7.9 s" (never carries the block to the basket, checked on the GIF frame), fail_02 slow step at the grasp.
* Missed: fail_00 (block knocked off the table): normal-looking motion, wrong outcome. `--end-check` did not catch it either (it only flagged ok_15 again).
* Flagged successes: ok_03 and ok_19 slow steps, ok_15 ends 3.3 s earlier than the reference.
* Only 3 public labelled failures: indicative, not proof.

**Gallery:** `docs/spin_fail01.gif` (real failure), `docs/tray_run11.gif` (tray, +3 s reach), `docs/lego_ep22.gif` (hover, `--min 0.5`). `examples/make_demo_gif.py` gained `--width`, `--alike`, `--min` and a short caption. (These three GIFs were replaced by the v1.0.0 ones and removed; they are in the git history.)

### Update: object check (`--object`, `--target`), the start of v3

**Why:** fail_00 (cube knocked off the turntable) passed, and the only hint came late: "B faster at A 8.9–12.3 s" = B 6.6 s, when the arm goes home without the carry. The cube falls at 4.7 s. The global fingerprint does not see the small cube (path cost flat at about 0.15 while it falls).

**Tried first, rejected (spinning table, global):**
* A huge speed-up means skipped: good runs show the same up to 41× (they skip the reference's pauses).
* A step much faster than in any good run (calibrated like SLOW STEP): fail_00 z 6.0 below the alarm level 8.8, and ok_23 flagged.
* B's final view patch by patch against all good runs' final views: points at the right cell (cube on the floor, 11× normal), but good runs reach 6.7× with only 13 to learn from.

**Object check** (`rollout_diff/objects.py`): Grounding DINO tiny (Apache-2.0, `transformers`) finds the object by name every 5th frame plus the last 5, at 480 px; the time is then pinned down frame by frame.
* About 0.6 s per frame on the laptop GPU (power-capped at 40 W, shared with another app); batches of 8 at 800 px overflowed 8 GB and crawled. The image preparation is only 26 ms.
* For "cube", the basket is often the best box (score 0.4–0.56 against 0.27–0.39 for the cube inside it), and a flat strip of red tape scores 0.21–0.33. So all boxes are kept, the object's size and shape (area, width/height) are learned from A's first second (the cube alone on the turntable), and only boxes within 4× area and 1.6× shape count, with score ≥ 0.25.
* Ends: good runs end at most 0.15 picture widths apart (about 2 cube sizes); fail_00 ends 0.29 from the nearest good end. Without a target: B fails when its end is more than 3 object sizes from A's. With `--target basket`: B fails when the object ends outside the best "basket" box of its last frame, if it ends inside in A ("basket" scores only 0.21–0.27, but it is always the best box).
* When: the first frame at its final place (within 1 object size) after the last frame elsewhere; or, when it is gone, the last frame it is seen.

| Runs (reference = one good run) | Good runs flagged | Failures flagged |
| :--- | :---: | :---: |
| Spinning table, `cube`, `--target basket` (ref ok_20) | 0 of 24 | 3 of 3 |
| Spinning table, `cube`, no target | 0 of 24 | 3 of 3 |
| Tray, `red cube`, `--target tray` (ref 22): odd runs 1–19, fail2 runs 0–9 (tray moved, blue distractor) | 0 of 10, 0 of 10 | – |
| Tray, no target | 0 of 10, 10 of 10 (the tray stands elsewhere) | – |
| Lego, `lego brick` (ref 0, runs 1–10) | skipped: not visible at the end (inside the box) | – |

* fail_00: "cube ends outside the basket (in A it ends inside); it arrives there at B 4.9 s" (it falls at 4.7 s). fail_01: "last seen at B 4.1 s" (picked up at 4.2 s, never placed). fail_02: "last seen at B 9.5 s". All checked on the frames.
* The picking rules were set while looking at the spinning-table runs, so those numbers are not an unseen test; the tray numbers are, apart from the target rule.
* `tests/test_objects.py`: the logic on made-up boxes (good, knocked off, gone, moved basket). `experiments/object_eval.py` caches the detector boxes in `data/cache/objects/`.

**Follow-ups after testing pairs by hand:**
* Without a calibration, "any step 1 s slower fails" failed 8–12 of 24 good runs. Now only doing something different fails (extra, skipped, early end, OBJECT); slower steps are listed, and judged only with `--floor`.
* ok_14 vs ok_15 failed with ENDS EARLY: ok_15's video stops right after the drop, the others go on while the arm returns to rest. When the object check confirms the result (new item OBJECT OK), ENDS EARLY and MORE TIME at A's last frame do not fail.
* With ok_14 as A, ok_17 lost its cube: seen at an angle on the turntable the cube's box is 0.7 wide/high, in the basket 1.2. The shape rule is now "at most 1.5x more stretched (long side / short side) than at A's start, counted from 1.2": cube boxes stretch 1.0–1.75 over all runs, the tape 2.25–3.0.
* With ok_04, 07, 11 or 18 as A, the "cube" learned at the start was the turntable or the basket (they outscore the cube there; asking for "cube. basket." does not help, the basket is still labelled cube). The object is now the best box at A's start that is no longer in the same place at A's end (overlap < 0.5).
* Every success as the reference in turn (25 x 27 pairs, motion and object check, no calibration): 0 of 600 good pairs fail, 75 of 75 failure pairs caught. Tray (unseen) unchanged: 0 of 10 good, 0 of 10 moved-tray runs flagged.
