"""Moving-camera guard and the end-to-end A vs B world comparison."""
import cv2
import numpy as np

from .changes import extract_world_changes
from .config import *  # noqa: F401,F403
from .match import match_with_refs


def _camera_motion_score(frames):
    """Detect moving / wrist-mounted cameras in <20 ms on CPU via global RANSAC affine shift
    on spatially stratified corners (plus phase correlation on edges).
    Fixed cameras (even with huge robot arms or spinning turntables) score <= 0.005;
    real wrist/gripper cameras score 0.14 - 0.25 (70x separation)."""
    n = len(frames)
    if n < 4:
        return 0.0
    step = max(1, n // 18)
    idx = list(range(0, n, step))
    if len(idx) < 3:
        idx = list(range(n))
    W = 240
    h0, w0 = frames.shape[1:3]
    H = max(64, round(h0 * W / w0))
    norm = float(min(H, W))
    hann = cv2.createHanningWindow((W, H), cv2.CV_32F)
    grays = [cv2.cvtColor(cv2.resize(frames[k], (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for k in idx]

    ransac_shifts = []
    pc_shifts = []
    th, tw = max(16, H // 4), max(16, W // 4)
    cx, cy = W * 0.5, H * 0.5
    for g0, g1 in zip(grays[:-1], grays[1:]):
        e0 = np.hypot(cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3))
        e1 = np.hypot(cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3))
        (dx, dy), resp = cv2.phaseCorrelate(e0, e1, hann)
        pc_shifts.append(float(np.hypot(dx, dy)) / norm if resp > 0.08 else 0.0)

        pts_list = []
        for r in range(4):
            for c in range(4):
                tile = g0[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
                p = cv2.goodFeaturesToTrack(tile, maxCorners=10, qualityLevel=0.03, minDistance=5)
                if p is not None:
                    p[:, 0, 0] += c * tw
                    p[:, 0, 1] += r * th
                    pts_list.append(p)
        if not pts_list:
            continue
        pts = np.concatenate(pts_list, axis=0)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, winSize=(21, 21), maxLevel=3)
        if p1 is None or st is None:
            continue
        ok = st.ravel() == 1
        if int(ok.sum()) < 12:
            continue
        M, inl = cv2.estimateAffinePartial2D(pts[ok, 0], p1[ok, 0], method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if M is not None and inl is not None and int(inl.sum()) >= 8:
            nx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
            ny = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
            ransac_shifts.append(float(np.hypot(nx - cx, ny - cy)) / norm)

    r_p80 = float(np.percentile(ransac_shifts, 80)) if ransac_shifts else 0.0
    p_p80 = float(np.percentile(pc_shifts, 80)) if pc_shifts else 0.0
    # Require RANSAC agreement (or strong edge shift when RANSAC also confirms camera movement)
    return max(r_p80, p_p80 if r_p80 >= 0.020 else 0.0)


def _median_edge_kept(frames):
    """Share of the frames' edge strength that survives in the per-pixel median over the video. A fixed camera keeps
    its background edges (0.62 to 0.95 measured on 17 laptop cameras, also a blank sheet); a moving camera blurs them
    (wrist 0.48). Also checks the top 65% alone so static bottom-mounted white gripper jaws cannot inflate the score."""
    if len(frames) < 4:
        return 1.0
    idx = np.linspace(0, len(frames) - 1, min(len(frames), 24)).astype(int)
    g = np.stack([cv2.cvtColor(cv2.resize(frames[k], (240, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
                  for k in idx]).astype(np.float32)
    edge = lambda x: float(np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)).mean())
    kept_full = edge(np.median(g, 0)) / max(float(np.mean([edge(x) for x in g])), 1e-6)
    top = g[:, :117, :]                                              # top 65%: excludes static bottom gripper jaws
    kept_top = edge(np.median(top, 0)) / max(float(np.mean([edge(x) for x in top])), 1e-6)
    return min(kept_full, kept_top)


def moving_camera(frames):
    """(moving?, global shift, median edges kept): checks full frame AND top 65% (plus a wider 7-frame stride on
    top 65% for slow wrist cameras) so static bottom-mounted gripper jaws can neither drag down RANSAC shift nor
    inflate median edge preservation, while blank upper walls on fixed cameras stay untouched."""
    s_full = _camera_motion_score(frames)
    h = frames.shape[1]
    top65 = frames[:, :max(32, int(h * 0.65))] if h >= 48 else frames
    s_top = _camera_motion_score(top65)
    idx7 = np.linspace(0, len(frames) - 1, min(len(frames), 7)).astype(int)
    s_wide = _camera_motion_score(top65[idx7]) if len(frames) >= 7 else 0.0
    # When full-frame RANSAC is rock-solid static (<0.008), only trust top65 if it also moves consistently step-to-step
    if s_full >= 0.008:
        shift = max(s_full, s_top, 0.5 * s_wide)
    else:
        shift = max(s_full, s_top if s_top >= MOVING_CAM_THR else 0.0)
    kept = _median_edge_kept(frames) if shift >= MOVING_CAM_THR else 1.0
    hard = (s_full >= MOVING_CAM_HARD_THR) or (
        s_full >= 0.008 and shift >= MOVING_CAM_HARD_THR and (s_wide >= 0.16 or kept < 0.72)
    )
    is_mv = hard or (shift >= MOVING_CAM_THR and kept < MEDIAN_KEPT_THR)
    return is_mv, shift, kept


def compare_world(fa, fb, use_robot_mask=True, goods=(), change_model=None, mask_model=None, match_model=None):
    """End-to-end blind world-change comparison of B against A (plus optional more good runs `goods`)."""
    mv_a, cm_a, kept_a = moving_camera(fa)
    mv_b, cm_b, kept_b = moving_camera(fb)
    cm_max = max(cm_a if mv_a else 0.0, cm_b if mv_b else 0.0)
    if mv_a or mv_b:
        return dict(
            findings=[dict(
                kind="SETUP DIFF",
                score=round(min(1.0, cm_max * 3.0), 2),
                box=None,
                info=True,
                detail=f"moving / wrist camera detected (camera shift {cm_max*100:.1f}%/step, background edges kept "
                       f"{min(kept_a, kept_b):.2f}) — "
                       f"--world-diff requires a fixed camera; use an overhead or third-person camera",
            )],
            flagged=False,
            score=0.0,
            heat_end=np.zeros((G, G), np.float32),
            matched=[],
            world_a=None,
            world_b=None,
            cam_motion=(cm_a, cm_b),
        )
    kw = dict(use_robot_mask=use_robot_mask, change_model=change_model, mask_model=mask_model)
    wa, wb = extract_world_changes(fa, **kw), extract_world_changes(fb, **kw)
    wg = [extract_world_changes(g, **kw) for g in goods]
    res = match_with_refs([wa] + wg, wb, match_model=match_model)
    res["world_a"] = wa
    res["world_b"] = wb
    res["cam_motion"] = (cm_a, cm_b)
    return res
