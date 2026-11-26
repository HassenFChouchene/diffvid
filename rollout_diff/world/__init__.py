"""Blind 1-vs-1 World-Change Diff for fixed-camera robot videos (zero VLM, 100% Apache-2.0).

Core principle:
  In any fixed-camera robot rollout, the robot arm is transient while task progress and failures
  live in the persistent world (what changed between start and end outside the robot). Comparing
  raw frames A_t vs B_t alarms whenever the arm shifts 3 cm; comparing fixed-pixel change maps
  alarms whenever a cup or cube sits 5 cm aside.

  Instead, for each video independently:
    1. Segment the moving robot arm (Grounding DINO tiny + SAM 2.1 small + adaptive per-video
       confidence & motion filter, Apache-2.0).
    2. Build clean per-pixel uncovered `start_plate` and `end_plate` from the earliest / latest
       still, robot-free frame per pixel (K=1 so newly placed objects are never averaged out with
       earlier empty frames), with robust quiet-pixel Lab white-balance alignment and zero-cliff fill.
    3. Extract changed world blobs (`start_plate -> end_plate`) using DINOv2-reg + shadow-invariant
       CIE Lab chroma + strong-contrast luminance cues.
    4. Match Policy A's world-change events to Policy B's 1-to-1 (Hungarian) by appearance
       (before, after, surrounding surface context, chroma transition, size, and soft position).

  Outputs objective, task-agnostic outcome diffs for ANY two blind videos:
    - MISSING OUTCOME : a world change happened in A that never happened in B
    - EXTRA CHANGE    : a world change happened in B that did not happen in A (spill, dropped part)
    - WRONG PLACE     : same kind of change happened, but on a different surface/container or far away
    - SAME OUTCOME    : matched cleanly (info-only when shifted), ignoring arm pose & table shadows
"""
