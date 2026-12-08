# Changelog

All notable changes to `diffvid` (called `rollout-diff` before 1.1.0) are documented here.

## [1.1.0] — 2026-12-08

### Changed
- **One name everywhere: `diffvid`.** The command is `diffvid` and the Python import is `import diffvid`.
  The old command `rollout-diff` and `import rollout_diff` still work (the import shows a deprecation warning).
- The optional VLM settings are now `DIFFVID_VLM_URL`, `DIFFVID_VLM_MODEL` and `DIFFVID_VLM_KEY` (were `ROLLOUT_DIFF_VLM_*`).
- README: who it is for, a one-command try on public Hub runs, and a "For teams" section.

### Added
- **`diffvid watch`**: live fixed-camera workcell check. Watches a webcam, RTSP camera, video folder or LeRobot dataset,
  splits it into work cycles, checks each cycle against a `.teach` model, shows a live operator page, writes JSONL events
  and can POST PASS / FAIL to a webhook.
- `check` and `watch`: `--ignore-distractors` ignores unchanged tabletop objects that don't match the taught task objects.
- Consensus workspace from the good runs, ECC image alignment, a task-object gate, and masking of the human in teleop videos.
- Detects an arm that is stuck at the end of a run.

### Fixed
- The image border left by ECC alignment no longer shows up as a change.
- `WRONG LAYOUT` is not reported when the robot hides most of the region.

The results table in the README was measured with 1.0.1; these changes were not re-measured on it.

## [1.0.1] — 2026-12-03

First release on PyPI, as `diffvid` (`rollout-diff` is too close to an existing PyPI project). The command stays `rollout-diff` and the Python import stays `rollout_diff`.

### Fixed
- `--cam` is optional: LeRobot runs pick a fixed (non-wrist) camera and print the available camera names.
- Calmer output: no Hugging Face symlink warnings, progress bars or harmless transformers warnings.
- A clear warning, with the install command, when PyTorch is CPU-only (the Windows `pip install torch` default).
- `teach` explains a task with 0 fixed regions; `check` and its report suggest `--objects` when a pass had mid-run moments.
- `check` prints PASS / FAIL and counts passed, passed with differences, and failed runs.
- Reports say "region" everywhere; region labels stay inside the picture.
- CI: the benchmark test skips without the downloaded data; `torchvision` added to the `world` extra.
- Shorter README, with a CUDA PyTorch install note for Windows.

## [1.0.0] — 2026-12-02

### Added
- **Teach once, check every run (`rollout-diff teach` / `rollout-diff check`)**:
  - Learns task regions, normal end states, active-time bounds, step-timing floors, and mid-run appearance profiles directly from 4+ good demonstrations with leave-one-out calibration — no VLM, no per-task rules, 100% Apache-2.0.
  - Task-agnostic end-state verdicts separating red failures (`UNEXPECTED`, `INCOMPLETE`, `WRONG TARGET`, `WRONG STATE`, `WRONG LAYOUT`) from amber informational differences (`SLOWER`, `FASTER`, `SLOW STEP`, `UNUSUAL`, `ALREADY DONE`, `SLIGHT SHIFT`, `POSE DIFF`).
  - **Two-scale `WRONG LAYOUT` check**: combines `4×4` spatial layout with `1×1` order-invariant region content so random pile order inside sorting bins doesn't false-alarm while wrong items are still caught.
  - **Cross-session lighting resilience (`self_bg`)**: automatically detects static-background luminance shifts and verifies flat bare surfaces against within-frame distant anchors without absorbing real objects.
  - **`ALREADY DONE` detection**: runs that start already in the goal state and finish cleanly report an amber `ALREADY DONE` note (`PASS`) instead of a false `INCOMPLETE` failure.
  - **Occluded-region guard**: skips `INCOMPLETE` when the robot arm hides most of a region on the end frame.
- **ROI-aware per-object tracking (`--objects`, SAM 2.1)**:
  - Tracks moved objects forward and new arrivals backward (`NOT PLACED`, `WRONG TARGET`, `DROPPED`, `STILL HELD`, `WRONG POSE`, `NOT MOVED`, `EXTRA`).
  - Learns target regions (`zone_id`), `N`-invariant anchor & rigid relative object offsets (`_scatter`), rotation-invariant elongation (`minAreaRect`), and end-appearance verification.
  - Includes SAM ID-switch teleport guard, frame-border sliver filter, and end-state cross-confirmed `DROPPED` detection.
- **Pixel-sharp Apache-2.0 robot cut-out (`rollout_diff/robot_mask.py`)**: built-in Grounding DINO tiny + SAM 2.1 small keyframe masker with pixel-sharp end-frame arm mask (zero custom weights required).

### Benchmarked (9 tasks, NVIDIA L4 GPU, 100% Apache-2.0)
- **Main 7 tasks (default mode):** `54/65 (83.1%)` fails caught, `3/36 (8.3%)` unseen good false alarms, `50/73 (68.5%)` faults localized, `12` false failure claims (`22m 34s` total, `~7.7 s/video`).
- **Blind 2 unseen LeRobot tasks (`blind_kapla`, `blind_glasses`, default mode):** `13/15 (86.7%)` fails caught, **`0/10 (0.0%)` false alarms**, `0` false failure claims.
- **With `--objects` (SAM 2.1 tracking, all 9 tasks):** `58/65 (89.2%)` main fails (`53/73` faults), `14/15 (93.3%)` blind fails (`1/10` blind FP), `12/36` main good FP (`1h 33m 10s` total).

### Packaging & CI
- Added `scipy` to core dependencies in `pyproject.toml` so `rollout-diff teach` / `check` and GitHub Actions CI run out of the box.
- Guarded optional training tests cleanly for public checkouts.

## [0.3.0]
- One-command Hugging Face Hub LeRobot v2.x & v3.0 episode loading (`owner/dataset#episode`), automatic start-scene mismatch banner, batch checkpoint HTML dashboard (`rollout-diff batch`), LocoTrack-S (`--track`), shareable `.mp4`/`.gif` export, Python API (`rollout_diff.diff`, `rollout_diff.batch`), and Gradio Space app.

## [0.2.1]
- Multi-spot onset-split `END DIFF`, `32×32` robot-free `OBJECT DIFF` channel, LeRobot joint-state `ARM DIFF`, and blind same-scene benchmark.

## [0.2.0]
- Robot-free `--world-diff` comparing start-to-end world changes with one-to-one pairing and SAM 2.1 object loss tracking.

## [0.1.0]
- Initial release: DINOv2 frame fingerprints, banded DTW timing diff, calibration floors, Grounding DINO `--object` check, and synced HTML reports.
