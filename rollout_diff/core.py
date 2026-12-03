"""rollout-diff core: read runs, fingerprint frames, line two runs up in time, label the differences.

A run is either a video file ("run.mp4") or one episode of a LeRobot v3 dataset folder ("folder#7").
"""
import functools
import json
import math
from pathlib import Path

import cv2
import numpy as np

# Defaults measured on two datasets (see PLAN.md): path cost p99 between good runs.
ALIKE = {"global": 0.22, "residual": 0.80}
IDLE = {"global": 0.02, "residual": 0.03}
# Spatial emergent diff defaults (measured across spin + BotFails).
SPATIAL_END_THR = 0.44      # persistent outcome diff (good 0.28-0.39, failures 0.48-0.87)
SPATIAL_MID_THR = 0.52      # mid-run transient trajectory/region diff (>= 0.5 s)
SPATIAL_SETUP_THR = 0.50    # initial t=0 scene setup diff (informational context)
SPATIAL_SPOT_CELL = 0.30    # once a run has an END DIFF: cells from here can belong to a listed spot
SPATIAL_SPOT_THR = 0.35     # ... and a spot besides the hottest needs a cell this high
SPATIAL_SPOT_CELLS = 3      # ... and this many cells (1-2 cell spots on the 16x16 grid were mostly fragments)
SPATIAL_SPOT_GAP_S = 2.0    # nearby cells that became different more than this apart are separate spots
SPATIAL_CHROMA_SCALE = 60.0 # CIE Lab Delta ab divisor to match [0..1] DINOv2 cosine distance scale
SPATIAL_ROBOT_RING = 1      # cells around the robot that are not compared either (the patch tolerance leaks into them)


# ---------------------------------------------------------------- reading runs
def _resize(f, size, width):
    if size:
        return cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
    h, w = f.shape[:2]
    return cv2.resize(f, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def _read(cap, first, n, step, size, width, source=None):
    try:
        if first > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        frames = []
        for k in range(n):
            if k % step != 0:
                if not cap.grab():
                    break
                continue
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(_resize(f, size, width), cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"Could not read any frames from video: {source or '<video>'}")
    return np.stack(frames)


def episode_frames(ep, fps=10, size=224, root=None, cam="side", width=384):
    """RGB frames of one episode of a local or Hugging Face Hub LeRobot dataset (v2.x or v3.0),
    resampled to `fps`. size: squash to size x size; size=None keeps aspect at `width`."""
    from .hub import resolve_lerobot_episode
    meta = resolve_lerobot_episode(root, int(ep), cam=cam)
    vpath = Path(meta["video_path"])
    if not vpath.exists():
        raise FileNotFoundError(f"Episode video file not found: {vpath}")
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video file: {vpath}")
    src_fps = meta["src_fps"] or cap.get(cv2.CAP_PROP_FPS) or fps
    length = meta["length"] if meta["length"] is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return _read(cap, meta["first_frame"], length, max(1, round(src_fps / fps)), size, width, source=vpath)


def video_frames(path, fps=10, size=224, width=384):
    """RGB frames of a whole video file, resampled to `fps`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video file: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return _read(cap, 0, n, max(1, round(src_fps / fps)), size, width, source=p)


def load_run(spec, fps=10, cam="side"):
    """'run.mp4' or 'lerobot_folder#episode' -> frames at `fps`, aspect kept (width 384)."""
    if "#" in str(spec):
        root, ep = str(spec).rsplit("#", 1)
        return episode_frames(int(ep), fps, size=None, root=root, cam=cam)
    return video_frames(spec, fps, size=None)


# ---------------------------------------------------------------- fingerprints
@functools.lru_cache(maxsize=1)
def _dinov2():
    import torch
    from .world.models import quiet_model_load, select_device
    dev = select_device()
    with quiet_model_load():
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(dev).eval()
    return m.half() if dev == "cuda" else m


def fingerprints(frames):
    """DINOv2-small (Apache-2.0): global token (N, 384) and patch tokens (N, 256, 384), one forward pass.
    Frames of any size are squashed to 224 x 224 first."""
    import torch
    if frames.shape[1:3] != (224, 224):
        frames = np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA) for f in frames])
    model = _dinov2()
    dev = next(model.parameters()).device
    use_half = next(model.parameters()).dtype == torch.float16
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    g, p = [], []
    with torch.no_grad():
        for s in range(0, len(frames), 32):
            x = torch.as_tensor(frames[s:s + 32], device=dev).permute(0, 3, 1, 2).float() / 255
            x = (x - mean) / std
            out = model.forward_features(x.half() if use_half else x)
            g.append(torch.nn.functional.normalize(out["x_norm_clstoken"].float(), dim=-1).cpu())
            p.append(torch.nn.functional.normalize(out["x_norm_patchtokens"].float(), dim=-1).cpu())
    return torch.cat(g).numpy(), torch.cat(p).numpy()


def residual_fp(*patch_runs):
    """Fingerprints that see the robot, not the scene: patch tokens minus the static scene (median patch
    token over all given runs), pooled 2x2 (16x16 -> 8x8 patches), flattened, normalised.
    Needed when the scene dominates the picture (busybox top camera: global token changes only
    0.004-0.01 per frame, residual 0.11-0.19)."""
    med = np.median(np.concatenate(patch_runs), 0)
    out = []
    for p in patch_runs:
        r = (p - med).reshape(len(p), 8, 2, 8, 2, -1).mean((2, 4)).reshape(len(p), -1)
        out.append(r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-8))
    return out


def trim_idle(g, thr=0.02, lag=1):
    """Index range [s, e) without the still frames at the start and the end.

    A frame is 'moving' when its fingerprint changes more than `thr` over `lag` frames (0.1 s), OR more
    than `1.5 * thr` over `5 * lag` frames (0.5 s) so slow/hesitating motion near the start or end is not
    chopped off as idle.
    """
    moving = np.flatnonzero(1 - (g[lag:] * g[:-lag]).sum(1) > thr)
    s = int(moving[0]) if len(moving) else len(g)
    e = int(moving[-1]) + lag + 1 if len(moving) else 0
    slow_lag = 5 * lag
    if len(g) > slow_lag:
        slow = np.flatnonzero(1 - (g[slow_lag:] * g[:-slow_lag]).sum(1) > 1.5 * thr)
        if len(slow):
            s = min(s, int(slow[0]))
            e = max(e, int(slow[-1]) + slow_lag + 1)
    if s >= e:
        return 0, len(g)
    return s, min(e, len(g))


# ---------------------------------------------------------------- alignment + labels
def dtw(D, radius=0.1, open_end=True, margin=0.15):
    """Banded DTW on the cost table D (rows = A frames, cols = B frames). Returns the path [(i, j)].

    Band: |j - i*(M-1)/(N-1)| <= r around the slanted diagonal, r = max(|N-M|, radius*max(N, M)),
    so the end stays reachable when the lengths differ. open_end: the path may end at (i, M-1)
    before A's end (B stopped early, the rest of A is then MISSING), but only when that is clearly
    cheaper per step than the full end: by more than `margin` (good runs end alike, so they keep
    the full end; measured on 45 good pairs).
    """
    N, M = D.shape
    r = max(abs(N - M), radius * max(N, M))
    C = np.full((N + 1, M + 1), np.inf)
    C[0, 0] = 0.0
    for i in range(1, N + 1):
        c = (i - 1) * (M - 1) / max(N - 1, 1)
        for j in range(max(1, math.ceil(c - r) + 1), min(M, math.floor(c + r) + 1) + 1):
            C[i, j] = D[i - 1, j - 1] + min(C[i - 1, j], C[i, j - 1], C[i - 1, j - 1])
    per_step = C[1:, M] / (np.arange(1, N + 1) + M)
    i = N
    if open_end and per_step.min() < (1 - margin) * per_step[-1]:
        i = int(np.argmin(per_step)) + 1
    j, path = M, []
    while (i, j) != (0, 0):
        path.append((i - 1, j - 1))
        i, j = min([(i - 1, j - 1), (i - 1, j), (i, j - 1)], key=lambda t: C[t])
    return path[::-1]


def label(path, D, alike):
    """One A frame <-> many B frames is SLOWER (alike) or EXTRA (not alike);
    many A <-> one B is FASTER or MISSING; the rest of A after an early end is MISSING.
    Returns (kind, axis, first, last, extra_frames, mean_cost) with frame numbers on that axis."""
    hunks = []
    for axis, (same_kind, new_kind) in ((0, ("SLOWER", "EXTRA")), (1, ("FASTER", "MISSING"))):
        runs = {}
        for i, j in path:
            runs.setdefault((i, j)[axis], []).append((i, j))
        keys = sorted(k for k, v in runs.items() if len(v) > 1)
        groups, cur = [], []                                   # neighbouring stretched frames -> one hunk
        for k in keys:
            if cur and k != cur[-1] + 1:
                groups.append(cur)
                cur = []
            cur.append(k)
        if cur:
            groups.append(cur)
        for g in groups:
            pairs = [pq for k in g for pq in runs[k][1:]]      # the extra pairs only
            cost = float(np.mean([D[pq] for pq in pairs]))
            hunks.append((same_kind if cost <= alike else new_kind, "A" if axis == 0 else "B",
                          g[0], g[-1], len(pairs), cost))
    last_a = path[-1][0]
    if last_a < D.shape[0] - 1:
        hunks.append(("MISSING", "A", last_a + 1, D.shape[0] - 1, D.shape[0] - 1 - last_a, float("nan")))
    return sorted(hunks, key=lambda h: h[2])


def group_hunks(hunks, path, gap=5):
    """One item per place in A where time was won or lost, for the report.

    Neighbouring SLOWER/EXTRA hunks (A frames at most `gap` apart) become one 'MORE TIME' item: how many
    seconds B spent there, split into slower (looks alike) and extra (looks different). The split is
    fragile near the threshold, the total is not. FASTER -> 'LESS TIME', MISSING inside -> 'SKIPPED',
    MISSING after B's end -> 'ENDS EARLY'. Frame numbers: A/B frames on the path (trimmed runs)."""
    items = []
    for kind, ax, k0, k1, n, cost in hunks:
        if ax == "A" and kind in ("SLOWER", "EXTRA"):
            last = items[-1] if items else None
            if last and last["kind"] == "MORE TIME" and k0 - last["a"][1] <= gap:
                last["a"][1] = k1
                last[kind.lower()] += n
                continue
            items.append({"kind": "MORE TIME", "a": [k0, k1], "slower": n * (kind == "SLOWER"),
                          "extra": n * (kind == "EXTRA")})
        elif kind == "FASTER":
            items.append({"kind": "LESS TIME", "b": [k0, k1], "frames": n})
        elif np.isnan(cost):
            items.append({"kind": "ENDS EARLY", "a": [k0, k1], "frames": n})
        else:
            items.append({"kind": "SKIPPED", "b": [k0, k1], "frames": n})
    for it in items:                                           # where the item is on the path and in the other run
        if "a" in it:
            js = [j for i, j in path if it["a"][0] <= i <= it["a"][1]]
            it["b"] = [min(js), max(js)] if js and it["kind"] != "ENDS EARLY" else None
            it["step"] = next(s for s, (i, _) in enumerate(path) if i >= it["a"][0]) if it["kind"] != "ENDS EARLY" else len(path) - 1
        else:
            iss = [i for i, j in path if it["b"][0] <= j <= it["b"][1]]
            it["a"] = [min(iss), max(iss)]
            it["step"] = next(s for s, (_, j) in enumerate(path) if j >= it["b"][0])
        it["frames"] = it.get("frames", it.get("slower", 0) + it.get("extra", 0))
    return items


# ---------------------------------------------------------------- spatial diff (where & when)
def lab_grid(frames, grid=16):
    """(N, grid, grid, 2) float32 CIE Lab (a*, b*) chroma per patch; None on blank/synthetic frames."""
    if frames is None or len(frames) == 0 or frames.max() == 0:
        return None
    out = np.empty((len(frames), grid, grid, 2), np.float32)
    for k, f in enumerate(frames):
        small = cv2.resize(f, (grid, grid), interpolation=cv2.INTER_AREA)
        out[k] = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)[..., 1:]
    return out


def _tol_min_cos(X, Y, rad=1):
    """Per cell of X (S, G, G, D): smallest cosine distance to Y within a (2*rad+1)^2 window."""
    if rad == 0:
        return 1.0 - (X * Y).sum(-1)
    G = X.shape[1]
    Yp = np.pad(Y, ((0, 0), (rad, rad), (rad, rad), (0, 0)), mode="edge")
    best = np.full(X.shape[:3], np.inf, np.float32)
    for du in range(2 * rad + 1):
        for dv in range(2 * rad + 1):
            best = np.minimum(best, 1.0 - (X * Yp[:, du:du + G, dv:dv + G]).sum(-1))
    return best


def _tol_min_l2(X, Y, rad=1):
    """Per cell of X (S, G, G, C): smallest L2 distance to Y within a (2*rad+1)^2 window."""
    if rad == 0:
        return np.linalg.norm(X - Y, axis=-1)
    G = X.shape[1]
    Yp = np.pad(Y, ((0, 0), (rad, rad), (rad, rad), (0, 0)), mode="edge")
    best = np.full(X.shape[:3], np.inf, np.float32)
    for du in range(2 * rad + 1):
        for dv in range(2 * rad + 1):
            best = np.minimum(best, np.linalg.norm(X - Yp[:, du:du + G, dv:dv + G], axis=-1))
    return best


def _medfilt1d(x, k=3):
    if k <= 1 or len(x) < 3:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=-1)


def _hot_region(grid_map, rel=0.60, floor=0.30):
    """Connected component around the peak cell -> normalized [x0, y0, x1, y1] box and boolean mask."""
    G = grid_map.shape[0]
    peak = float(grid_map.max())
    r, c = np.unravel_index(int(np.argmax(grid_map)), grid_map.shape)
    thr = max(floor, rel * peak)
    mask = (grid_map >= thr).astype(np.uint8)
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    comp = labels == labels[r, c]
    if not comp.any():
        comp = np.zeros_like(grid_map, dtype=bool)
        comp[r, c] = True
    ys, xs = np.nonzero(comp)
    box = [round(float(xs.min()) / G, 4), round(float(ys.min()) / G, 4),
           round(float(xs.max() + 1) / G, 4), round(float(ys.max() + 1) / G, 4)]
    return box, comp


def _combined_patch_diff(Xa, Xb, La=None, Lb=None, rad=1, chroma_scale=SPATIAL_CHROMA_SCALE):
    dp = np.maximum(_tol_min_cos(Xa, Xb, rad), _tol_min_cos(Xb, Xa, rad))
    if La is not None and Lb is not None:
        dc = np.maximum(_tol_min_l2(La, Lb, rad), _tol_min_l2(Lb, La, rad)) / chroma_scale
        return np.maximum(dp, np.minimum(dc, 1.5))
    return dp


def robot_cover(mask_fn, frames, grid=16, chunk=32):
    """(N, grid, grid) share of each patch the robot covers, per frame, from a robot cut-out model
    `mask_fn(frames, idx, run_motion) -> (K, H, W) bool` (the same hook as world_diff's mask_model)."""
    from .world.plates import _frame_motion_envelope
    mot = _frame_motion_envelope(frames)
    out = []
    for s in range(0, len(frames), chunk):
        for m in mask_fn(frames, np.arange(s, min(s + chunk, len(frames))), mot):
            out.append(cv2.resize(m.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def _robot_cells(cover, thr=0.1):
    """(S, G, G) robot cover -> cells not to compare: touched by the robot, plus a SPATIAL_ROBOT_RING-cell ring (the
    3x3 patch tolerance lets a neighbouring arm cell leak in)."""
    k = np.ones((2 * SPATIAL_ROBOT_RING + 1,) * 2, np.uint8)
    return np.stack([cv2.dilate((c > thr).astype(np.uint8), k) > 0 for c in cover])


def _end_spots(end_map, M_seen, tb, fps, end_thr):
    """Separate end spots of a run that differs at the end, hottest first, plus each cell's onset step (when it
    became different for good: last step its smoothed value was below half its end value). Cells >= SPATIAL_SPOT_CELL
    join a spot through cells up to 2 apart (bridges one-cell gaps) whose onsets (in B time `tb`) are
    <= SPATIAL_SPOT_GAP_S apart. The hottest spot is always kept; others need SPATIAL_SPOT_CELLS cells and a cell
    >= SPATIAL_SPOT_THR. Tuned on BotFails dish runs (the 3 misplaced plates of anomaly 5 -> 3 spots)."""
    S, (H, W) = len(M_seen), end_map.shape
    k = min(5, S if S % 2 == 1 else max(1, S - 1))
    cells = end_map >= SPATIAL_SPOT_CELL
    onset = np.zeros(end_map.shape, int)
    for y, x in zip(*np.nonzero(cells)):
        below = np.flatnonzero(_medfilt1d(M_seen[:, y, x], k=k) < 0.5 * end_map[y, x])
        onset[y, x] = min(int(below[-1] + 1) if len(below) else 0, S - 1)
    gap = SPATIAL_SPOT_GAP_S * fps
    lab, n = np.zeros(end_map.shape, int), 0
    for y, x in zip(*np.nonzero(cells)):                       # flood fill: neighbours that changed at about the same time
        if lab[y, x]:
            continue
        n += 1
        lab[y, x], todo = n, [(y, x)]
        while todo:
            cy, cx = todo.pop()
            for ny in range(max(0, cy - 2), min(H, cy + 3)):
                for nx in range(max(0, cx - 2), min(W, cx + 3)):
                    if cells[ny, nx] and not lab[ny, nx] and abs(int(tb[onset[ny, nx]]) - int(tb[onset[cy, cx]])) <= gap:
                        lab[ny, nx] = n
                        todo.append((ny, nx))
    parts = sorted((lab == i for i in range(1, n + 1)), key=lambda p: -float(end_map[p].max()))
    return parts[:1] + [p for p in parts[1:] if int(p.sum()) >= SPATIAL_SPOT_CELLS
                        and float(end_map[p].max()) >= SPATIAL_SPOT_THR], onset


def spatial_diff(pa, pb, path, trim_a, trim_b, fps, la=None, lb=None,
                 end_thr=SPATIAL_END_THR, mid_thr=SPATIAL_MID_THR, setup_thr=SPATIAL_SETUP_THR, rad=1,
                 ra=None, rb=None):
    """Locate WHERE (16x16 grid) and WHEN along the DTW path B diverges visually from A.

    Uses baseline-subtracted emergent diff: M_new(s) = max(0, M(s) - M_init), where M(s) combines
    bidirectional 3x3-tolerant DINOv2 patch cosine distance and CIE Lab chroma distance. Emits up to
    three objective spatial categories:
      - SETUP DIFF   (info): regions that already differed at t=0 before motion began
      - MID-RUN DIFF:        localized region/trajectory divergence lasting >= 0.5 s mid-run
      - END DIFF:            persistent divergence that stays different until the end of the run
    `ra`, `rb` (from `robot_cover`): cells the robot covers in A's or B's frame are not compared, so an arm in
    another pose is not a difference.
    """
    G = int(round(pa.shape[1] ** 0.5))
    pa_g = pa.reshape(len(pa), G, G, -1).astype(np.float32)
    pb_g = pb.reshape(len(pb), G, G, -1).astype(np.float32)
    sa, sb = trim_a[0], trim_b[0]
    ia = np.array([i + sa for i, _ in path], dtype=int)
    jb = np.array([j + sb for _, j in path], dtype=int)

    # Baseline initial setup diff from the first few frames of A and B
    k0 = min(3, len(pa_g), len(pb_g))
    La0 = la[:k0] if la is not None else None
    Lb0 = lb[:k0] if lb is not None else None
    M0 = np.median(_combined_patch_diff(pa_g[:k0], pb_g[:k0], La0, Lb0, rad=rad), axis=0, keepdims=True)

    La = la[ia] if la is not None else None
    Lb = lb[jb] if lb is not None else None
    M = _combined_patch_diff(pa_g[ia], pb_g[jb], La, Lb, rad=rad)
    M_new = np.clip(M - M0, 0.0, None)
    M_seen = M_new                     # for END DIFF timing: a cell hidden by the arm keeps its last seen value
    if ra is not None and rb is not None:
        skip = _robot_cells(np.maximum(ra[ia], rb[jb]))
        M_new[skip] = 0.0
        M0 = M0 * ~_robot_cells(np.maximum(ra[:k0], rb[:k0]).max(0, keepdims=True))
        last = np.where(skip, 0, np.arange(len(skip))[:, None, None])
        np.maximum.accumulate(last, axis=0, out=last)
        M_seen = np.take_along_axis(M_new, last, axis=0)

    S = len(path)
    flat = M_new.reshape(S, -1)
    k_top = min(4, flat.shape[1])
    curve = np.sort(flat, axis=1)[:, -k_top:].mean(1).astype(np.float32)
    heat = np.clip(M_new * 255.0, 0, 255).astype(np.uint8)

    items = []

    # 1. SETUP DIFF (informational): regions already different at t=0
    setup_map = M0[0]
    setup_score = float(np.sort(setup_map.ravel())[-k_top:].mean())
    if setup_score >= setup_thr:
        sbox, _ = _hot_region(setup_map, rel=0.60, floor=0.35)
        items.append(dict(
            kind="SETUP DIFF",
            a=[0, 0],
            b=[0, 0],
            step=0,
            end_step=0,
            peak_step=0,
            score=round(setup_score, 3),
            thr=round(float(setup_thr), 3),
            box=sbox,
            frames=0,
            info=True,
        ))

    # 2. END DIFF: persistent outcome difference over the last 0.5 s of the aligned path
    tail = max(1, min(S, max(2, fps // 2)))
    end_map = np.median(M_new[-tail:], axis=0)
    # If DTW open_end stopped A early (B ended early), also compare A's true final frames against B's true final frames
    len_a_tr = trim_a[1] - trim_a[0]
    if len(path) and path[-1][0] < len_a_tr - tail and len(pa_g) >= tail and len(pb_g) >= tail:
        la_e = la[-tail:] if la is not None else None
        lb_e = lb[-tail:] if lb is not None else None
        M_te = np.clip(_combined_patch_diff(pa_g[-tail:], pb_g[-tail:], la_e, lb_e, rad=rad) - M0, 0.0, None)
        if ra is not None and rb is not None:
            M_te[_robot_cells(np.maximum(ra[-tail:], rb[-tail:]))] = 0.0
        end_map = np.maximum(end_map, np.median(M_te, axis=0))
    end_score = float(np.sort(end_map.ravel())[-k_top:].mean())
    end_s0 = S
    if end_score >= end_thr:
        # Whether the run differs at the end is decided above and stays strict. Once it does, every spot that differs
        # is listed (from a lower bar), each with its own box and start time. Touching spots are split by WHEN each
        # cell became different for good: plates put down one after another touch, but change seconds apart.
        parts, onset = _end_spots(end_map, M_seen, jb, fps, end_thr)
        # Merge secondary spots whose bounding boxes substantially overlap an earlier hotter spot (avoids splitting
        # one continuous spill+wipe into 4 overlapping fragments while preserving touching side-by-side objects).
        def _b_iou(b1, b2):
            ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter <= 0.0:
                return 0.0
            a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
            a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
            return inter / max(a1 + a2 - inter, 1e-6)
        merged_parts = []
        for part in parts:
            ys, xs = np.nonzero(part)
            b = [float(xs.min()) / G, float(ys.min()) / G, float(xs.max() + 1) / G, float(ys.max() + 1) / G]
            hit_k = next((k for k, (_, kb) in enumerate(merged_parts) if _b_iou(b, kb) >= 0.18), None)
            if hit_k is not None:
                mp = merged_parts[hit_k][0] | part
                mys, mxs = np.nonzero(mp)
                mb = [float(mxs.min()) / G, float(mys.min()) / G, float(mxs.max() + 1) / G, float(mys.max() + 1) / G]
                merged_parts[hit_k] = (mp, mb)
            else:
                merged_parts.append((part, b))
        parts = [p for p, _ in merged_parts]
        for n_part, part in enumerate(parts):
            ys, xs = np.nonzero(part)
            box = [round(float(xs.min()) / G, 4), round(float(ys.min()) / G, 4),
                   round(float(xs.max() + 1) / G, 4), round(float(ys.max() + 1) / G, 4)]
            s0 = int(np.median(onset[part]))
            if float(end_map[part].max()) >= end_thr:          # weaker spots don't shorten the MID-RUN search
                end_s0 = min(end_s0, s0)
            items.append(dict(
                kind="END DIFF",
                a=[int(ia[s0] - sa), int(ia[-1] - sa)],
                b=[int(jb[s0] - sb), int(jb[-1] - sb)],
                step=s0,
                end_step=S - 1,
                peak_step=S - 1,
                score=round(end_score if n_part == 0 else float(np.sort(end_map[part])[-k_top:].mean()), 3),
                thr=round(float(end_thr), 3),
                box=box,
                frames=int(S - s0),
            ))

    # 3. MID-RUN DIFF: transient trajectory/arm/object divergences lasting >= 0.5 s before end_s0
    if end_s0 > 2:
        c_sm = _medfilt1d(curve[:end_s0], k=min(3, end_s0 if end_s0 % 2 == 1 else max(1, end_s0 - 1)))
        hot = np.flatnonzero(c_sm >= mid_thr)
        min_len = max(3, round(0.5 * fps))
        gap_merge = max(2, fps // 3)
        spans = []
        for idx in hot:
            idx = int(idx)
            if spans and idx - spans[-1][1] <= gap_merge:
                spans[-1][1] = idx
            else:
                spans.append([idx, idx])
        mid_items = []
        for s0, s1 in spans:
            if s1 - s0 + 1 < min_len:
                continue
            peak_s = int(s0 + np.argmax(curve[s0:s1 + 1]))
            span_map = np.median(M_new[s0:s1 + 1], axis=0)
            use_map = span_map if span_map.max() >= 0.30 else M_new[peak_s]
            mbox, mcomp = _hot_region(use_map, rel=0.60, floor=0.30)
            # When robot-masked, drop 1-2 cell edge/cable specks (requires >= SPATIAL_SPOT_CELLS unless very strong)
            if ra is not None and rb is not None and int(mcomp.sum()) < SPATIAL_SPOT_CELLS and float(curve[peak_s]) < 0.80:
                continue
            cand = dict(
                kind="MID-RUN DIFF",
                a=[int(ia[s0] - sa), int(ia[s1] - sa)],
                b=[int(jb[s0] - sb), int(jb[s1] - sb)],
                step=s0,
                end_step=s1,
                peak_step=peak_s,
                score=round(float(curve[peak_s]), 3),
                thr=round(float(mid_thr), 3),
                box=mbox,
                frames=int(s1 - s0 + 1),
            )
            # Merge repeated mid-run flickers at the same spatial spot within <= 3.0 s
            if mid_items:
                prev = mid_items[-1]
                pbox = prev["box"]
                ix0, iy0 = max(mbox[0], pbox[0]), max(mbox[1], pbox[1])
                ix1, iy1 = min(mbox[2], pbox[2]), min(mbox[3], pbox[3])
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                a1 = (mbox[2] - mbox[0]) * (mbox[3] - mbox[1])
                a2 = (pbox[2] - pbox[0]) * (pbox[3] - pbox[1])
                iou = inter / max(a1 + a2 - inter, 1e-6)
                if (s0 - prev["end_step"]) <= 3 * fps and iou >= 0.25:
                    prev["a"][1] = max(prev["a"][1], cand["a"][1])
                    prev["b"][1] = max(prev["b"][1], cand["b"][1])
                    prev["end_step"] = max(prev["end_step"], cand["end_step"])
                    prev["frames"] = int(prev["end_step"] - prev["step"] + 1)
                    prev["box"] = [round(min(pbox[0], mbox[0]), 4), round(min(pbox[1], mbox[1]), 4),
                                   round(max(pbox[2], mbox[2]), 4), round(max(pbox[3], mbox[3]), 4)]
                    if cand["score"] > prev["score"]:
                        prev["score"] = cand["score"]
                        prev["peak_step"] = cand["peak_step"]
                    continue
            mid_items.append(cand)
        items.extend(mid_items)

    # Order execution diffs chronologically (keep SETUP DIFF first if present)
    items.sort(key=lambda it: (0 if it["kind"] == "SETUP DIFF" else 1, it["step"]))

    # Up to 3 well-separated keyframes for the HTML summary strip, only for reported differences (raw peaks below
    # the alarm levels drew boxes on quiet runs)
    min_sep = max(fps * 2, S // 6, 1)
    candidates = []
    for it in items:
        if it["kind"] == "END DIFF":
            candidates.append((it["step"], float(it["score"]), "End diff starts", it["box"]))
            candidates.append((S - 1, float(it["score"]), "End state", it["box"]))
        elif it["kind"] == "MID-RUN DIFF":
            candidates.append((it["peak_step"], float(it["score"]), "Mid-run diff", None))
    peaks = []
    for s, sc, lbl, box in candidates:
        if all(abs(s - p["step"]) >= min_sep for p in peaks):
            pbox = box or _hot_region(M_new[s], rel=0.60, floor=0.25)[0]
            peaks.append(dict(step=int(s), score=round(float(sc), 3), label=lbl, box=pbox))
            if len(peaks) >= 3:
                break
    peaks.sort(key=lambda p: p["step"])

    return dict(curve=curve, heat=heat, end_score=round(end_score, 3), end_thr=round(float(end_thr), 3),
                mid_thr=round(float(mid_thr), 3), setup_score=round(setup_score, 3),
                items=items, peaks=peaks)


def task_patches(first, last, k=16):
    """Where the task acts: the k patches that differ most between the reference's first and last frame.
    Meaningful only when the robot is back in its start pose at the end (then only the task's effect differs)."""
    return np.argsort(1 - (first * last).sum(-1))[-k:]


def end_distance(a_last, b_last, task):
    """How different B's final view is from A's, on the task patches only (mean 1 - cosine)."""
    return float((1 - (a_last[task] * b_last[task]).sum(-1)).mean())


def timing(res):
    """For every frame of A (untrimmed numbering): the time in B (s) when it happens; NaN where A is not on the path."""
    sa, sb, fps = res["trim_a"][0], res["trim_b"][0], res["fps"]
    total, count = np.zeros(res["len_a"]), np.zeros(res["len_a"])
    for i, j in res["path"]:
        total[i + sa] += j + sb
        count[i + sa] += 1
    t = np.full(res["len_a"], np.nan)
    t[count > 0] = total[count > 0] / count[count > 0] / fps
    return t


def durations(t, w):
    """How long B needs for every window of w frames of A."""
    return t[w:] - t[:-w]


def _fp(run):
    """Frames -> (global, patch) fingerprints; an already fingerprinted run (a tuple) is passed through."""
    return run if isinstance(run, tuple) else fingerprints(run)


def _build_peaks(items, M_new, fps, S):
    min_sep = max(fps * 2, S // 6, 1)
    candidates = []
    for it in items:
        k = it["kind"]
        if k in ("END DIFF", "OBJECT DIFF"):
            candidates.append((it["step"], float(it["score"]), "Object diff" if k == "OBJECT DIFF" else "End diff starts", it.get("box")))
            candidates.append((S - 1, float(it["score"]), "End state", it.get("box")))
        elif k in ("MID-RUN DIFF", "ARM DIFF"):
            candidates.append((it["peak_step"], float(it["score"]), "Arm diff" if k == "ARM DIFF" else "Mid-run diff", it.get("box")))
    peaks = []
    for s, sc, lbl, box in candidates:
        if all(abs(s - p["step"]) >= min_sep for p in peaks):
            pbox = box or _hot_region(M_new[s], rel=0.60, floor=0.25)[0]
            peaks.append(dict(step=int(s), score=round(float(sc), 3), label=lbl, box=pbox))
            if len(peaks) >= 3:
                break
    peaks.sort(key=lambda p: p["step"])
    return peaks


START_SCENE_MEAN_THR = 0.28    # mean 3x3-tolerant frame-0 patch distance (same-scene max across 74 pairs: 0.210)
START_SCENE_GLOBAL_THR = 0.35  # global frame-0 DINOv2 cosine distance (same-scene max across 74 pairs: 0.315)


def start_scene_score(first_a, first_b, first_ga=None, first_gb=None, rad=1):
    """How much the initial frames of A and B differ across the whole scene.

    Returns `(mean_patch_dist, global_dist)`. Using whole-frame mean patch distance (>= 0.28) and global
    DINOv2 distance (>= 0.35) avoids false alarms from minor arm/lighting shifts on same-scene pairs
    (0/74 flagged across fixed-camera benchmarks) while warning on different backgrounds or major layout changes.
    """
    g_dist = 0.0
    if first_ga is not None and first_gb is not None:
        g_dist = float(1.0 - np.dot(np.asarray(first_ga, np.float32), np.asarray(first_gb, np.float32)))
    if first_a is None or first_b is None or first_a.ndim != 2 or first_a.shape[0] != 256 or first_b.shape != first_a.shape:
        return 0.0, g_dist
    G = 16
    xa = first_a.reshape(1, G, G, -1).astype(np.float32)
    xb = first_b.reshape(1, G, G, -1).astype(np.float32)
    dm = np.maximum(_tol_min_cos(xa, xb, rad=rad), _tol_min_cos(xb, xa, rad=rad))[0]
    return float(dm.mean()), g_dist


def compare(fa, fb, fps=10, fp="global", alike=None, idle=None, spatial=True,
            spatial_thr=SPATIAL_END_THR, mid_thr=SPATIAL_MID_THR, robot=None,
            channels=False, arm_diff=False, track=False, spec_a=None, spec_b=None, goods=None, log=None):
    """Line up run B against run A (frames, or fingerprints from `fingerprints` to skip the model).
    Returns a dict with the path, labels, grouped items, trims, and (when full patches are available)
    spatial diff maps + SETUP DIFF / MID-RUN DIFF / END DIFF items. `robot`: a robot cut-out model (see
    `robot_cover`); the spatial diff then skips the cells the robot covers. When `channels=True`, also runs
    the OBJECT DIFF (32x32 robot-free plates) and LeRobot joint-state ARM DIFF (plus visual arm-mask
    diff when `arm_diff=True`, and LocoTrack-S Apache-2.0 point-track enrichment when `track=True`)."""
    _log = log or (lambda _msg: None)
    dev_note = ""
    if log is not None and not (isinstance(fa, tuple) and isinstance(fb, tuple)):
        try:
            import torch
            dev_note = f" on {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else " on CPU"
        except Exception:
            pass
    _log(f"Stage: extracting DINOv2-small fingerprints{dev_note} "
         f"(A: {len(fa[0]) if isinstance(fa, tuple) else len(fa)} frames, "
         f"B: {len(fb[0]) if isinstance(fb, tuple) else len(fb)} frames) ...")
    ga, pa = _fp(fa)
    gb, pb = _fp(fb)
    ends = dict(first_a=pa[0], first_b=pb[0], last_a=pa[-1], last_b=pb[-1])  # patch tokens for start/end checks
    start_mean, start_glob = start_scene_score(pa[0], pb[0], ga[0], gb[0])
    start_diff = max(start_mean, start_glob)
    start_warn = (
        f"Start scenes differ (frame-0 patch mean {start_mean:.2f}, global {start_glob:.2f}) — "
        "runs appear to have different starting layouts; rollout-diff works best on same-scene pairs."
    ) if (start_mean >= START_SCENE_MEAN_THR or start_glob >= START_SCENE_GLOBAL_THR) else None
    _log(f"  fingerprints ready (start-scene diff {start_diff:.2f})")
    if fp == "residual":
        ga, gb = residual_fp(pa, pb)
    alike = ALIKE[fp] if alike is None else alike
    idle = IDLE[fp] if idle is None else idle
    lag = max(1, fps // 10)
    _log("Stage: trimming idle edges & DTW time alignment ...")
    sa, ea = trim_idle(ga, thr=idle, lag=lag)
    sb, eb = trim_idle(gb, thr=idle, lag=lag)
    D = 1 - ga[sa:ea] @ gb[sb:eb].T
    path = dtw(D)
    hunks = label(path, D, alike)
    tim_items = group_hunks(hunks, path)
    _log(f"  aligned {len(path)} steps (active A {sa / fps:.1f}-{ea / fps:.1f}s, "
         f"B {sb / fps:.1f}-{eb / fps:.1f}s, {len(tim_items)} timing hunk(s))")
    sp = None
    if spatial and len(pa) == len(ga) and len(pb) == len(gb) and pa.ndim == 3 and pa.shape[1] == 256:
        la = lab_grid(fa) if isinstance(fa, np.ndarray) else None
        lb = lab_grid(fb) if isinstance(fb, np.ndarray) else None
        ra = rb = None
        kf_a = kf_b = None
        if robot is not None and isinstance(fa, np.ndarray) and isinstance(fb, np.ndarray):
            _log("Stage: segmenting robot arm masks (A & B) ...")
            ra, rb = robot_cover(robot, fa), robot_cover(robot, fb)
        elif channels and isinstance(fa, np.ndarray) and isinstance(fb, np.ndarray):
            from .robot_mask import estimate_robot_cover
            _log("Stage: segmenting robot arm masks (built-in Apache-2.0 Grounding DINO + SAM 2.1) ...")
            ra, kf_a = estimate_robot_cover(fa, log=_log, return_keyframes=True)
            rb, kf_b = estimate_robot_cover(fb, log=_log, return_keyframes=True)
        _log("Stage: computing 16x16 spatial visual diff (DINOv2 + CIE Lab) ...")
        sp = spatial_diff(pa, pb, path, (sa, ea), (sb, eb), fps, la=la, lb=lb,
                          end_thr=spatial_thr, mid_thr=mid_thr, ra=ra, rb=rb)
        _log(f"  spatial diff ready (end score {sp['end_score']:.2f}, {len(sp['items'])} spot(s))")
        if channels and isinstance(fa, np.ndarray) and isinstance(fb, np.ndarray):
            from .arm_diff import compare_arms
            from .object_diff import compare_objects, merge_channel_items
            stub = dict(path=path, trim_a=(sa, ea), trim_b=(sb, eb), fps=fps)
            extra_g = []
            for gf in (goods or []):
                if not isinstance(gf, np.ndarray):
                    continue
                if robot is not None:
                    gr = robot_cover(robot, gf)
                else:
                    from .robot_mask import estimate_robot_cover
                    gr = estimate_robot_cover(gf, log=_log)
                extra_g.append((gf, gr))
            _log(f"Stage: running 32x32 robot-free OBJECT DIFF"
                 + (f" (+{len(extra_g)} extra good ref(s))" if extra_g else "") + " ...")
            obj_items = compare_objects(fa, fb, stub, mask_model=robot, ra=ra, rb=rb,
                                        extra_goods=extra_g, log=_log, kf_a=kf_a, kf_b=kf_b)
            _log(f"  found {len(obj_items)} object diff(s)")
            if track and obj_items:
                from .point_diff import enrich_object_diffs
                _log(f"Stage: tracking {len(obj_items)} differing object(s) with LocoTrack-S ...")
                prev_det = [it.get("detail", "") for it in obj_items]
                obj_items = enrich_object_diffs(fa, fb, obj_items, stub, ra=ra, rb=rb)
                n_ann = sum(1 for old_d, it in zip(prev_det, obj_items) if it.get("detail", "") != old_d)
                n_arr = sum(1 for it in obj_items if it.get("track"))
                _log(f"  LocoTrack-S tracked {n_ann}/{len(obj_items)} object(s) ({n_arr} motion arrow(s))")
            elif track:
                _log("Stage: skipping LocoTrack-S (no differing objects to track)")
            merged = merge_channel_items(sp["items"], obj_items=obj_items, fps=fps)
            has_end = any(it["kind"] in ("END DIFF", "OBJECT DIFF") for it in merged)
            extra_ra = [gr for _, gr in extra_g if gr is not None]
            _log("Stage: checking ARM DIFF & merging channels ...")
            arm_items = compare_arms(fa, fb, stub, ra=ra, rb=rb, pa=pa, pb=pb, la=la, lb=lb,
                                     spec_a=spec_a, spec_b=spec_b, has_end_diff=has_end,
                                     joints_only=not arm_diff, extra_ra=extra_ra)
            merged = merge_channel_items(merged, arm_items=arm_items, fps=fps)
            merged.sort(key=lambda it: (0 if it["kind"] == "SETUP DIFF" else 1, it["step"]))
            sp["items"] = merged
            sp["peaks"] = _build_peaks(merged, sp["heat"].astype(np.float32) / 255.0, fps, len(path))
            _log(f"  channels merged ({len(arm_items)} arm diff(s) -> {len(merged)} total visual item(s))")
    return dict(path=path, hunks=hunks, items=tim_items, trim_a=(sa, ea), trim_b=(sb, eb),
                len_a=len(ga), len_b=len(gb), fps=fps, fp=fp, alike=alike,
                cost=[float(D[p]) for p in path], spatial=sp,
                spatial_items=sp["items"] if sp else [],
                start_scene_score=round(start_diff, 3), start_scene_warning=start_warn, **ends)


# ---------------------------------------------------------------- calibration from good runs
MIN_EXTRA = 0.2       # s; a step must take at least this much longer before the timing check looks at it
SCALES = (1, 2, 3)    # window sizes in seconds for the timing check


def _band(rows, fps):
    import warnings
    rows = np.stack(rows)
    with warnings.catch_warnings():                    # windows outside the moving part have no data (NaN)
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(rows, 0)
        spread = 1.4826 * np.nanmedian(np.abs(rows - med), 0)
    return med, np.maximum(spread, 1 / fps)            # below one frame the timing cannot be measured


def _worst(d, med, spread):
    excess = d - med
    z = np.where(excess >= MIN_EXTRA, excess / spread, 0.0)
    z = np.nan_to_num(z)
    k = int(np.argmax(z))
    return float(z[k]), k


def _robust_upper(vals, mult=1.1):
    """Upper alarm threshold: max(vals)*mult for small sets; drops the single top outlier when N >= 10
    so one mislabelled calibration run cannot blind the detector."""
    s = sorted(float(v) for v in vals)
    ref = s[-2] if len(s) >= 10 else s[-1]
    return mult * ref


def calibrate(ref_frames, good, fps=10, fp="global", log=print):
    """Learn what 'normal' looks like from good runs, all compared to one reference run.

    good: list of frame arrays of good runs. Returns a dict that `check_floor` uses:
      alike      p99 path cost between the reference and good runs
      timing     per window size: median time per A window, robust spread, alarm threshold
                 (leave-one-out over the good runs: robust upper bound x1.1)
      end        task patches (reference first vs last frame) and the threshold for 'the final view
                 differs' there (robust upper bound x1.1).
      spatial    learned spatial end-diff threshold (when full patches are available)."""
    if len(good) < 3:
        raise ValueError("calibrate needs at least 3 good runs besides the reference")
    costs, T, lasts, sp_ends = [], [], [], []
    ref = _fp(ref_frames)
    ref_lab = lab_grid(ref_frames) if isinstance(ref_frames, np.ndarray) else None
    for n, fb in enumerate(good):
        res = compare(ref, fb, fps=fps, fp=fp, spatial=False)
        costs += res["cost"]
        T.append(timing(res))
        lasts.append(res["last_b"])
        if len(ref[1]) == len(ref[0]) and ref[1].ndim == 3 and ref[1].shape[1] == 256:
            _, pb = _fp(fb)
            if len(pb) == res["len_b"] and pb.ndim == 3 and pb.shape[1] == 256:
                lb = lab_grid(fb) if isinstance(fb, np.ndarray) else None
                sp = spatial_diff(ref[1], pb, res["path"], res["trim_a"], res["trim_b"], fps, la=ref_lab, lb=lb)
                sp_ends.append(sp["end_score"])
        log(f"  good run {n + 1}/{len(good)}: {res['len_b'] / fps:.1f} s, path cost median {np.median(res['cost']):.3f}")
    task = task_patches(res["first_a"], res["last_a"])
    ends = [end_distance(res["last_a"], last, task) for last in lasts]
    timing_floor = []
    for s in SCALES:
        w = round(s * fps)
        D = [durations(t, w) for t in T]
        loo = [_worst(D[k], *_band(D[:k] + D[k + 1:], fps))[0] for k in range(len(D))]
        med, spread = _band(D, fps)
        timing_floor.append(dict(seconds=s, w=w, thr=_robust_upper(loo, 1.1), med=med.tolist(), spread=spread.tolist()))
    out = dict(fps=fps, fp=fp, alike=float(np.percentile(costs, 99)), runs=len(good), len_ref=len(ref[0]),
               timing=timing_floor, end=dict(task=task.tolist(), thr=_robust_upper(ends, 1.1), good=ends))
    if sp_ends:
        out["spatial"] = dict(end_thr=round(_robust_upper(sp_ends, 1.15), 3), good=sp_ends)
    return out


def check_floor(res, floor, end_check=False):
    """Timing check (and, if asked, the experimental end-state check) of one comparison against a
    calibration. Returns extra items."""
    fps, t, out = res["fps"], timing(res), []
    for sc in floor["timing"]:
        med, spread = np.array(sc["med"], float), np.array(sc["spread"], float)
        d = durations(t, sc["w"])
        if len(d) != len(med):
            raise ValueError("the reference run differs from the one used for calibration")
        z, k = _worst(d, med, spread)
        if z > sc["thr"]:
            out.append(dict(kind="SLOW STEP", a=[k, k + sc["w"]], took=float(d[k]), normal=float(med[k]),
                            spread=float(spread[k]), z=z, seconds=float(d[k] - med[k])))
    if out:                                            # report the window size that stands out most
        out = [max(out, key=lambda it: it["z"] / next(s["thr"] for s in floor["timing"]
                                                       if s["w"] == it["a"][1] - it["a"][0]))]
    if end_check:
        d = end_distance(res["last_a"], res["last_b"], np.array(floor["end"]["task"]))
        if d > floor["end"]["thr"]:
            out.append(dict(kind="END DIFFERS", a=[res["len_a"] - 1, res["len_a"] - 1], seconds=0.0,
                            dist=d, thr=floor["end"]["thr"]))
    return out
