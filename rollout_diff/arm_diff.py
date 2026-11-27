"""Step 4 Arm Channel (docs/optimizeproject.md): compare where the robot arm went and when.

Uses LeRobot joint states (`observation.state`) when both recordings provide them; otherwise compares
the DTW-aligned arm region (`ra`, `rb` from `robot_cover`) using DINOv2 + CIE Lab appearance (`pa`, `pb`,
`la`, `lb`) gated by a clean, reference-only physical check:

  1. Measure `self_world_change(A)`: how much the robot-free scene changed from start to end of A.
  2. When A leaves no lasting change on the world (`self_world_change(A) < ARM_STATIC_WORLD_THR`, e.g.
     button pressing / probing / inspection), the arm trajectory IS the task — compare the arm along the
     DTW path (`ARM_MID_THR` for >= 0.3 s, or `ARM_END_THR` at the end) to catch wrong button presses and
     wrong end poses with zero false items on normal runs.
  3. On world-changing tasks (`self_world_change(A) >= ARM_STATIC_WORLD_THR`), mid-run arm paths naturally
     vary when grasping objects; only report an `ARM DIFF` when the arm is stuck far out of A's end pose
     (`ARM_STUCK_END_THR` + footprint divergence).
"""
from pathlib import Path

import cv2
import numpy as np

from .core import _combined_patch_diff, _hot_region, _medfilt1d, _robot_cells

ARM_STATIC_WORLD_THR = 0.22  # self_world_change(A) below this -> arm-only task (e.g. buttons)
ARM_MASK_THR = 0.25          # cell belongs to arm above this occupancy
ARM_MIN_CELLS = 6            # both runs must clearly show the arm (>= 6 cells on 16x16)
ARM_MID_THR = 0.68           # arm-only task: sustained mid-run arm divergence threshold
ARM_END_THR = 0.45           # arm-only task: end arm-pose divergence threshold
ARM_STUCK_END_THR = 0.78     # world-changing task: stuck-arm end divergence threshold
ARM_STUCK_OUT_THR = 0.35     # world-changing task: arm cells outside A's dilated end arm
ARM_JOINT_THR = 0.45         # normalized joint-space L2 divergence threshold (LeRobot parquet)
ARM_TIME_TOL_STEPS = 4       # local temporal tolerance for joint-state comparison


def _load_lerobot_joints(spec, fps=10):
    """If `spec` is a LeRobot v3 folder#ep with a data parquet containing `observation.state`, return
    (N, D) float32 resampled to `fps`; otherwise None."""
    if not spec or "#" not in str(spec):
        return None
    root_s, ep_s = str(spec).rsplit("#", 1)
    root = Path(root_s)
    meta = root / "meta/episodes/chunk-000/file-000.parquet"
    data = root / "data/chunk-000/file-000.parquet"
    if not meta.exists() or not data.exists():
        return None
    try:
        import json
        import pandas as pd
        info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
        src_fps = info.get("fps", 30)
        ep = int(ep_s)
        df = pd.read_parquet(data, columns=["episode_index", "observation.state"])
        sub = df[df["episode_index"] == ep]["observation.state"].tolist()
        if not sub:
            return None
        arr = np.asarray(sub, dtype=np.float32)
        step = max(1, round(src_fps / fps))
        return arr[::step]
    except Exception:
        return None


def _spans_from_curve(hot, min_len, gap_merge=3):
    spans = []
    for idx in np.flatnonzero(hot):
        idx = int(idx)
        if spans and idx - spans[-1][1] <= gap_merge:
            spans[-1][1] = idx
        else:
            spans.append([idx, idx])
    return [(s0, s1) for s0, s1 in spans if s1 - s0 + 1 >= min_len]


def _self_world_change(pa_g, la, ra):
    """How much the robot-free scene changed from start to end of reference run A (top-4 cells mean)."""
    k = min(3, len(pa_g))
    if k < 1:
        return 1.0
    la0 = la[:k] if la is not None else None
    la1 = la[-k:] if la is not None else None
    M_se = _combined_patch_diff(pa_g[:k], pa_g[-k:], la0, la1, rad=1)
    skip = _robot_cells(np.maximum(ra[:k], ra[-k:]))
    M_se[skip] = 0.0
    m_med = np.median(M_se, axis=0)
    return float(np.sort(m_med.ravel())[-min(4, m_med.size):].mean())


def _end_out_frac(ma, mb):
    """Bidirectional fraction of arm cells falling outside the other arm (+1-cell dilation)."""
    na, nb = int(ma.sum()), int(mb.sum())
    if na < ARM_MIN_CELLS or nb < ARM_MIN_CELLS:
        return 0.0
    kern = np.ones((3, 3), np.uint8)
    da = cv2.dilate(ma.astype(np.uint8), kern) > 0
    db = cv2.dilate(mb.astype(np.uint8), kern) > 0
    return max(float((mb & ~da).sum()) / nb, float((ma & ~db).sum()) / na)


def compare_arms(fa, fb, res, ra=None, rb=None, pa=None, pb=None, la=None, lb=None,
                 spec_a=None, spec_b=None, has_end_diff=False):
    """Compare robot arm trajectories along DTW path `res['path']`.

    Uses LeRobot joint states if both runs provide them; otherwise uses DINOv2+Lab appearance inside the
    m5 arm mask (`ra`, `rb`), gated on `self_world_change(A)` so arm-only tasks (e.g. buttons) get full
    trajectory comparison while world-changing tasks only flag a catastrophically stuck end arm (when no
    world END DIFF already explains the end failure).
    """
    fps = res.get("fps", 10)
    path = res.get("path") or []
    if not path:
        return []
    sa, sb = res["trim_a"][0], res["trim_b"][0]
    ia = np.array([i + sa for i, _ in path], dtype=int)
    jb = np.array([j + sb for _, j in path], dtype=int)
    S = len(path)

    # 1) Joint-state path when both LeRobot parquets exist
    qa = _load_lerobot_joints(spec_a, fps=fps)
    qb = _load_lerobot_joints(spec_b, fps=fps)
    if qa is not None and qb is not None and len(qa) > ia.max() and len(qb) > jb.max():
        scale = np.maximum(np.std(np.concatenate([qa, qb], axis=0), axis=0), 0.15)
        d_joint = np.empty(S, np.float32)
        for s in range(S):
            t_lo, t_hi = max(0, s - ARM_TIME_TOL_STEPS), min(S, s + ARM_TIME_TOL_STEPS + 1)
            diffs = np.linalg.norm((qb[jb[s]] - qa[ia[t_lo:t_hi]]) / scale, axis=-1) / np.sqrt(qa.shape[1])
            d_joint[s] = float(diffs.min())
        sm = _medfilt1d(d_joint, k=min(5, S if S % 2 == 1 else max(1, S - 1)))
        min_len = max(3, int(round(1.0 * fps)))
        items = []
        for s0, s1 in _spans_from_curve(sm >= ARM_JOINT_THR, min_len=min_len):
            pk = int(s0 + np.argmax(sm[s0:s1 + 1]))
            box = None
            if rb is not None and jb[pk] < len(rb):
                m = rb[jb[pk]] >= ARM_MASK_THR
                if m.any():
                    ys, xs = np.nonzero(m)
                    G = float(m.shape[0])
                    box = [round(float(xs.min()) / G, 4), round(float(ys.min()) / G, 4),
                           round(float(xs.max() + 1) / G, 4), round(float(ys.max() + 1) / G, 4)]
            items.append(dict(
                kind="ARM DIFF",
                a=[int(ia[s0] - sa), int(ia[s1] - sa)],
                b=[int(jb[s0] - sb), int(jb[s1] - sb)],
                step=s0, end_step=s1, peak_step=pk,
                score=round(float(sm[pk]), 2), thr=ARM_JOINT_THR,
                box=box, frames=int(s1 - s0 + 1), info=False,
                detail=f"arm joint path diverges at B {jb[s0]/fps:.1f}-{jb[s1]/fps:.1f} s (z={sm[pk]:.2f})",
            ))
        return items

    # 2) Visual m5 arm-mask path (requires ra, rb and DINOv2 patch tokens pa, pb)
    if ra is None or rb is None or pa is None or pb is None:
        return []
    G = int(round(pa.shape[1] ** 0.5))
    pa_g = pa.reshape(len(pa), G, G, -1).astype(np.float32)
    pb_g = pb.reshape(len(pb), G, G, -1).astype(np.float32)

    arm_only_task = _self_world_change(pa_g, la, ra) < ARM_STATIC_WORLD_THR
    tail = max(1, min(S, max(2, fps // 2)))
    k_top = min(4, G * G)
    k0 = min(3, len(pa_g), len(pb_g))
    La0 = la[:k0] if la is not None else None
    Lb0 = lb[:k0] if lb is not None else None

    # Fast path for world-changing tasks: only check the last `tail` frames (0.01s vs 2.5s!)
    if not arm_only_task:
        if has_end_diff:
            return []
        arm_a_t = ra[ia[-tail:]] >= ARM_MASK_THR
        arm_b_t = rb[jb[-tail:]] >= ARM_MASK_THR
        both_t = (arm_a_t.reshape(tail, -1).sum(1) >= ARM_MIN_CELLS) & (arm_b_t.reshape(tail, -1).sum(1) >= ARM_MIN_CELLS)
        if not both_t.any():
            return []
        end_out = _end_out_frac(arm_a_t[-1], arm_b_t[-1])
        if end_out < ARM_STUCK_OUT_THR:
            return []
        M0 = np.median(_combined_patch_diff(pa_g[:k0], pb_g[:k0], La0, Lb0, rad=1), axis=0, keepdims=True)
        La_t = la[ia[-tail:]] if la is not None else None
        Lb_t = lb[jb[-tail:]] if lb is not None else None
        Mt = np.clip(_combined_patch_diff(pa_g[ia[-tail:]], pb_g[jb[-tail:]], La_t, Lb_t, rad=1) - M0, 0.0, None)
        ac_t = _robot_cells(np.maximum(ra[ia[-tail:]], rb[jb[-tail:]]))
        Mt = np.where(ac_t & both_t[:, None, None], Mt, 0.0)
        end_map = np.median(Mt, axis=0)
        end_score = float(np.sort(end_map.ravel())[-k_top:].mean())
        if end_score < ARM_STUCK_END_THR:
            return []
        box, _ = _hot_region(end_map, rel=0.55, floor=0.30)
        s0 = max(0, S - tail)
        return [dict(
            kind="ARM DIFF",
            a=[int(ia[s0] - sa), int(ia[-1] - sa)],
            b=[int(jb[s0] - sb), int(jb[-1] - sb)],
            step=s0, end_step=S - 1, peak_step=S - 1,
            score=round(end_score, 2), thr=ARM_STUCK_END_THR,
            box=box, frames=int(S - s0), info=False,
            detail=f"arm stuck in a different end pose (score {end_score:.2f})",
        )]

    # Arm-only task (e.g. buttons): full-path arm trajectory comparison
    M0 = np.median(_combined_patch_diff(pa_g[:k0], pb_g[:k0], La0, Lb0, rad=1), axis=0, keepdims=True)
    La = la[ia] if la is not None else None
    Lb = lb[jb] if lb is not None else None
    M = _combined_patch_diff(pa_g[ia], pb_g[jb], La, Lb, rad=1)
    M_new = np.clip(M - M0, 0.0, None)

    arm_cells = _robot_cells(np.maximum(ra[ia], rb[jb]))
    arm_a_bin = ra[ia] >= ARM_MASK_THR
    arm_b_bin = rb[jb] >= ARM_MASK_THR
    both_arm = (arm_a_bin.reshape(S, -1).sum(1) >= ARM_MIN_CELLS) & (arm_b_bin.reshape(S, -1).sum(1) >= ARM_MIN_CELLS)
    M_arm = np.where(arm_cells & both_arm[:, None, None], M_new, 0.0)

    curve = np.sort(M_arm.reshape(S, -1), axis=1)[:, -k_top:].mean(1).astype(np.float32)
    end_map = np.median(M_arm[-tail:], axis=0)
    end_score = float(np.sort(end_map.ravel())[-k_top:].mean())
    items = []
    end_s0 = S
    if end_score >= ARM_END_THR:
        box, comp = _hot_region(end_map, rel=0.55, floor=0.30)
        vals = M_arm[:, comp]
        reg_c = np.sort(vals, axis=1)[:, -min(4, vals.shape[1]):].mean(1)
        reg_sm = _medfilt1d(reg_c, k=min(5, S if S % 2 == 1 else max(1, S - 1)))
        below = np.flatnonzero(reg_sm < 0.70 * ARM_END_THR)
        s0 = min(int(below[-1] + 1) if len(below) else 0, S - 1)
        end_s0 = s0
        items.append(dict(
            kind="ARM DIFF",
            a=[int(ia[s0] - sa), int(ia[-1] - sa)],
            b=[int(jb[s0] - sb), int(jb[-1] - sb)],
            step=s0, end_step=S - 1, peak_step=S - 1,
            score=round(end_score, 2), thr=ARM_END_THR,
            box=box, frames=int(S - s0), info=False,
            detail=f"arm ends in a different pose from B {jb[s0]/fps:.1f} s to end (score {end_score:.2f})",
        ))

    if end_s0 > 2:
        c_sm = _medfilt1d(curve[:end_s0], k=min(3, end_s0 if end_s0 % 2 == 1 else max(1, end_s0 - 1)))
        min_len = max(3, int(round(0.3 * fps)))
        for s0, s1 in _spans_from_curve(c_sm >= ARM_MID_THR, min_len=min_len, gap_merge=max(3, fps // 2)):
            pk = int(s0 + np.argmax(curve[s0:s1 + 1]))
            span_map = np.median(M_arm[s0:s1 + 1], axis=0)
            box, _ = _hot_region(span_map if span_map.max() >= 0.30 else M_arm[pk], rel=0.55, floor=0.30)
            items.append(dict(
                kind="ARM DIFF",
                a=[int(ia[s0] - sa), int(ia[s1] - sa)],
                b=[int(jb[s0] - sb), int(jb[s1] - sb)],
                step=s0, end_step=s1, peak_step=pk,
                score=round(float(curve[pk]), 2), thr=ARM_MID_THR,
                box=box, frames=int(s1 - s0 + 1), info=False,
                detail=f"arm trajectory diverges at B {jb[s0]/fps:.1f}-{jb[s1]/fps:.1f} s (peak {curve[pk]:.2f})",
            ))

    return items
