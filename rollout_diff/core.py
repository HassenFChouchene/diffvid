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


# ---------------------------------------------------------------- reading runs
def _resize(f, size, width):
    if size:
        return cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
    h, w = f.shape[:2]
    return cv2.resize(f, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def _read(cap, first, n, step, size, width):
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames = []
    for k in range(n):
        ok, f = cap.read()
        if not ok:
            break
        if k % step == 0:
            frames.append(cv2.cvtColor(_resize(f, size, width), cv2.COLOR_BGR2RGB))
    return np.stack(frames)


def episode_frames(ep, fps=10, size=224, root=None, cam="side", width=384):
    """RGB frames of one episode of a LeRobot v3 dataset folder, resampled to `fps`.
    size: squash to size x size (what the model sees); size=None keeps the aspect at `width` (for the report).
    ponytail: reads only meta/episodes/chunk-000/file-000.parquet; big datasets have more files."""
    import pandas as pd
    root = Path(root)
    info = json.load(open(root / "meta/info.json"))
    key = f"observation.images.{cam}"
    row = pd.read_parquet(root / "meta/episodes/chunk-000/file-000.parquet").set_index("episode_index").loc[ep]
    video = root / info["video_path"].format(video_key=key, chunk_index=int(row[f"videos/{key}/chunk_index"]),
                                             file_index=int(row[f"videos/{key}/file_index"]))
    src_fps = info["fps"]
    first = round(row[f"videos/{key}/from_timestamp"] * src_fps)
    return _read(cv2.VideoCapture(str(video)), first, int(row["length"]), max(1, round(src_fps / fps)), size, width)


def video_frames(path, fps=10, size=224, width=384):
    """RGB frames of a whole video file, resampled to `fps`."""
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return _read(cap, 0, n, max(1, round(src_fps / fps)), size, width)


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
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").cuda().eval().half()


def fingerprints(frames):
    """DINOv2-small (Apache-2.0): global token (N, 384) and patch tokens (N, 256, 384), one forward pass.
    Frames of any size are squashed to 224 x 224 first."""
    import torch
    if frames.shape[1:3] != (224, 224):
        frames = np.stack([cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA) for f in frames])
    model = _dinov2()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    g, p = [], []
    with torch.no_grad():
        for s in range(0, len(frames), 32):
            x = torch.as_tensor(frames[s:s + 32], device="cuda").permute(0, 3, 1, 2).float() / 255
            out = model.forward_features(((x - mean) / std).half())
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
        out.append(r / np.linalg.norm(r, axis=1, keepdims=True))
    return out


def trim_idle(g, thr=0.02, lag=1):
    """Index range [s, e) without the still frames at the start and the end.

    A frame is 'still' when its fingerprint changes less than thr from the frame `lag` frames
    before. Use lag = fps / 10, so the change is always measured over 0.1 s.
    ponytail: fixed thr measured on svla_so101 at 10 fps (still 0.006-0.017, moving 0.025-0.15);
    calibrate it per camera from good runs.
    """
    moving = np.flatnonzero(1 - (g[lag:] * g[:-lag]).sum(1) > thr)
    if len(moving) == 0:
        return 0, len(g)
    return int(moving[0]), int(moving[-1]) + lag + 1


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


def compare(fa, fb, fps=10, fp="global", alike=None, idle=None):
    """Line up run B against run A (frames, or fingerprints from `fingerprints` to skip the model).
    Returns a dict with the path, labels, grouped items and trims."""
    ga, pa = _fp(fa)
    gb, pb = _fp(fb)
    ends = dict(first_a=pa[0], last_a=pa[-1], last_b=pb[-1])      # patch tokens for the end-state check
    if fp == "residual":
        ga, gb = residual_fp(pa, pb)
    alike = ALIKE[fp] if alike is None else alike
    idle = IDLE[fp] if idle is None else idle
    lag = max(1, fps // 10)
    sa, ea = trim_idle(ga, thr=idle, lag=lag)
    sb, eb = trim_idle(gb, thr=idle, lag=lag)
    D = 1 - ga[sa:ea] @ gb[sb:eb].T
    path = dtw(D)
    hunks = label(path, D, alike)
    return dict(path=path, hunks=hunks, items=group_hunks(hunks, path), trim_a=(sa, ea), trim_b=(sb, eb),
                len_a=len(ga), len_b=len(gb), fps=fps, fp=fp, alike=alike,
                cost=[float(D[p]) for p in path], **ends)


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


def calibrate(ref_frames, good, fps=10, fp="global", log=print):
    """Learn what 'normal' looks like from good runs, all compared to one reference run.

    good: list of frame arrays of good runs. Returns a dict that `check_floor` uses:
      alike      p99 path cost between the reference and good runs
      timing     per window size: median time per A window, robust spread, alarm threshold
                 (leave-one-out over the good runs: the largest z a good run reaches, x1.1)
      end        task patches (reference first vs last frame) and the threshold for 'the final view
                 differs' there (largest good-run end distance, x1.1). Experimental, see README."""
    if len(good) < 3:
        raise ValueError("calibrate needs at least 3 good runs besides the reference")
    costs, T, lasts = [], [], []
    ref = _fp(ref_frames)
    for n, fb in enumerate(good):
        res = compare(ref, fb, fps=fps, fp=fp)
        costs += res["cost"]
        T.append(timing(res))
        lasts.append(res["last_b"])
        log(f"  good run {n + 1}/{len(good)}: {res['len_b'] / fps:.1f} s, path cost median {np.median(res['cost']):.3f}")
    task = task_patches(res["first_a"], res["last_a"])
    ends = [end_distance(res["last_a"], last, task) for last in lasts]
    timing_floor = []
    for s in SCALES:
        w = round(s * fps)
        D = [durations(t, w) for t in T]
        loo = [_worst(D[k], *_band(D[:k] + D[k + 1:], fps))[0] for k in range(len(D))]
        med, spread = _band(D, fps)
        timing_floor.append(dict(seconds=s, w=w, thr=1.1 * max(loo), med=med.tolist(), spread=spread.tolist()))
    return dict(fps=fps, fp=fp, alike=float(np.percentile(costs, 99)), runs=len(good), len_ref=len(ref[0]),
                timing=timing_floor, end=dict(task=task.tolist(), thr=1.1 * max(ends), good=ends))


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
