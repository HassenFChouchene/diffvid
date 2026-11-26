"""Normal profile: learn from normal runs what normally varies, then show only what is unusual in a new run.

Comparing B with one reference A shows every place where two normal runs happen to differ (the object lands a
bit elsewhere, the arm takes another path), so real differences drown. Here, per moment of the reference and per
image cell (16 x 16), B counts as normal when at least one normal run looks like it there (3 x 3 cells and +/- 1
frame of tolerance). How far B is from its nearest normal run is then compared with how far the normal runs are
from each other (leave-one-out), and only what lasts 0.5 s counts. The result is a ranked list of UNUSUAL
regions with their start time and a box, plus a heat map that is empty where B behaves like some normal run.

Measured before writing this (experiments/region_nn_eval.py, spinning table, 12 normal runs): the three real
failures scored 90-98, normal runs about 22; the knocked-off cube was boxed on the floor from B 5.0 s (it lands at
4.9 s). Comparing with A alone gave failures 29 vs normal 14, with heavy overlap.
"""
import numpy as np

from .core import compare

DIMS = 64          # patch tokens are projected to 64 dims (PCA of A's patches) to keep profiles small
KEEP = 5           # frames (0.5 s at 10 fps): a difference must last this long
MERGE = 2          # frames: unusual stretches closer than this are one item


def _torch():
    import torch
    return torch, ("cuda" if torch.cuda.is_available() else "cpu")


def basis(p, dims=DIMS, sample=20000, seed=0):
    """PCA basis (384 x dims) of the reference's patch tokens."""
    x = p.reshape(-1, p.shape[-1]).astype(np.float32)
    if len(x) > sample:
        x = x[np.random.default_rng(seed).choice(len(x), sample, replace=False)]
    _, _, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
    return vt[:dims].T.astype(np.float32)


def reduce(p, B):
    """(n, 256, 384) patch tokens -> (n, 16, 16, dims) float16, unit length."""
    x = p.reshape(-1, p.shape[-1]).astype(np.float32) @ B
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return x.reshape(len(p), 16, 16, -1).astype(np.float16)


def aligned(res, red_b, len_a):
    """B's reduced patches matched to every A frame (mean over matched B frames), and a mask of A frames on the path."""
    sa, sb = res["trim_a"][0], res["trim_b"][0]
    X = np.zeros((len_a,) + red_b.shape[1:], np.float16)
    mask = np.zeros(len_a, bool)
    match = {}
    for i, j in res["path"]:
        match.setdefault(i + sa, []).append(j + sb)
    for i, js in match.items():
        x = red_b[js].astype(np.float32).mean(0)
        X[i] = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        mask[i] = True
    return X, mask, match


def _tol_min(torch, X, Y):
    """Per cell of X (n, 16, 16, d): smallest cosine distance to Y's cells within one cell."""
    Yp = torch.nn.functional.pad(Y.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
    best = None
    for du in range(3):
        for dv in range(3):
            d = 1 - (X * Yp[:, du:du + 16, dv:dv + 16]).sum(-1)
            best = d if best is None else torch.minimum(best, d)
    return best


def nn_distance(X, mask, pool):
    """(len A, 256): per A frame and cell, the distance of X to the nearest pool run (3 x 3 cells, +/- 1 frame).
    pool: list of (patches (len A, 16, 16, d), mask). NaN where X is not on the path."""
    torch, dev = _torch()
    n = len(X)
    Xg = torch.as_tensor(X, device=dev).float()
    best = torch.full((n, 16, 16), float("inf"), device=dev)
    for Y, ymask in pool:
        Yg = torch.as_tensor(Y, device=dev).float()
        for dt in (-1, 0, 1):
            src = np.arange(n) + dt
            ok = (src >= 0) & (src < n) & mask
            ok[ok] = ymask[src[ok]]
            if ok.any():
                oi = torch.as_tensor(np.flatnonzero(ok), device=dev)
                si = torch.as_tensor(src[ok], device=dev)
                a, b = Xg[oi], Yg[si]
                best[oi] = torch.minimum(best[oi], torch.maximum(_tol_min(torch, a, b), _tol_min(torch, b, a)))
    out = best.cpu().numpy().reshape(n, 256)
    out[~mask] = np.nan
    out[np.isinf(out)] = np.nan
    return out


def _stats(Ds):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S = np.stack(Ds)
        med = np.nanmedian(S, 0)
        spread = 1.4826 * np.nanmedian(np.abs(S - med), 0)
        typical = np.nanmedian(spread, 0, keepdims=True)      # per cell over the whole run
        floor = np.nanmedian(spread)
    spread = np.fmax(np.fmax(spread, typical), floor)
    return np.nan_to_num(med, nan=0.0).astype(np.float32), np.nan_to_num(spread, nan=floor).astype(np.float32)


def persistent(D, med, spread, keep=KEEP):
    """z per (A frame, cell), kept only where it lasts `keep` frames: the minimum over the next frames."""
    z = (D - med) / spread
    z[~np.isfinite(z)] = -np.inf
    zp = np.full_like(z, -np.inf)
    for i in range(len(z) - keep + 1):
        zp[i] = z[i:i + keep].min(0)
    return zp


def _upper(vals, mult=1.1):
    s = sorted(float(v) for v in vals)
    return mult * (s[-2] if len(s) >= 10 else s[-1])      # one odd normal run must not blind the check


def build(A, goods, fps=10, log=print):
    """Profile from the reference A and normal runs, all as fingerprints (global, patches (n, 256, 384)).
    goods: iterable; full patch tokens are dropped after use. Returns (profile dict, light runs for calibrate)."""
    Bs = basis(A[1])
    a_red = reduce(A[1], Bs)
    pool, light = [], []
    for n, G in enumerate(goods):
        res = compare(A, G, fps=fps, spatial=False)
        X, m, _ = aligned(res, reduce(G[1], Bs), len(A[0]))
        pool.append((X, m))
        light.append((G[0], G[1][[0, -1]]))                    # what calibrate needs: global + first/last patches
        log(f"  normal run {n + 1}: aligned")
    self_a = (a_red, np.ones(len(a_red), bool))
    D = [nn_distance(X, m, [self_a] + pool[:k] + pool[k + 1:]) for k, (X, m) in enumerate(pool)]
    loo = []
    for k in range(len(D)):
        zp = persistent(D[k], *_stats(D[:k] + D[k + 1:]))
        loo.append(float(zp.max()))
    med, spread = _stats(D)
    prof = dict(basis=Bs, a=a_red, good=np.stack([X for X, _ in pool]), masks=np.stack([m for _, m in pool]),
                med=med, spread=spread, thr=_upper(loo), loo=np.array(loo, np.float32), fps=fps)
    log(f"  normal runs score up to {max(loo):.1f} when left out -> unusual above {prof['thr']:.1f}")
    return prof, light


def save(prof, path):
    np.savez(path, **prof)


def load(path):
    z = np.load(path)
    return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def _box(cells):
    ys, xs = np.nonzero(cells.reshape(16, 16))
    return [round(xs.min() / 16, 4), round(ys.min() / 16, 4), round((xs.max() + 1) / 16, 4), round((ys.max() + 1) / 16, 4)]


def check(prof, A, B, res):
    """Unusual regions of B against the profile, ranked (strongest first), in the report's spatial format.
    A, B: fingerprints (B with full patch tokens); res: compare(A, B) (same reference as the profile)."""
    import cv2
    len_a = len(A[0])
    if len_a != len(prof["a"]):
        raise ValueError("the reference run differs from the one the profile was made with")
    thr = float(prof["thr"])
    X, m, match = aligned(res, reduce(B[1], prof["basis"]), len_a)
    pool = [(prof["a"], np.ones(len_a, bool))] + list(zip(prof["good"], prof["masks"]))
    zp = persistent(nn_distance(X, m, pool), prof["med"], prof["spread"])
    level = zp.max(1)                                           # per A frame: the most unusual cell

    items, hot = [], np.flatnonzero(level > thr)
    spans = []
    for i in hot:
        if spans and i - spans[-1][1] <= MERGE:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    sa, sb = res["trim_a"][0], res["trim_b"][0]
    step_of = {}
    for s, (i, j) in enumerate(res["path"]):
        step_of.setdefault(i + sa, s)
    for i0, i1 in spans:
        ip = i0 + int(np.argmax(level[i0:i1 + 1]))
        c = int(np.argmax(zp[ip]))
        cells = (zp[ip] > thr).astype(np.uint8).reshape(16, 16)
        _, lab = cv2.connectedComponents(cells, connectivity=8)
        region = lab == lab[c // 16, c % 16]
        b0, b1 = min(match[i0]), max(match[i1])
        items.append(dict(kind="UNUSUAL", a=[i0 - sa, i1 - sa], b=[b0 - sb, b1 - sb], step=step_of.get(i0, 0),
                          end_step=step_of.get(i1, 0), peak_step=step_of.get(ip, 0), score=round(float(level[ip]) / thr, 2),
                          thr=1.0, box=_box(region), frames=int(i1 - i0 + 1)))
    items.sort(key=lambda it: -it["score"])
    if not items:                                               # show where B is closest to unusual, as information
        ip = int(np.argmax(level))
        if np.isfinite(level[ip]):
            c = int(np.argmax(zp[ip]))
            cell = np.zeros(256, bool)
            cell[c] = True
            items.append(dict(kind="MOST DIFFERENT", a=[ip - sa, ip - sa], b=[min(match[ip]) - sb] * 2,
                              step=step_of.get(ip, 0), end_step=step_of.get(ip, 0), peak_step=step_of.get(ip, 0),
                              score=round(float(level[ip]) / thr, 2), thr=1.0, box=_box(cell), frames=0, info=True))

    rows = np.array([i + sa for i, _ in res["path"]])
    rel = np.clip(zp[rows] / thr, 0, 2)                        # 1.0 = the level no normal run reaches
    rel[~np.isfinite(rel)] = 0
    curve = (rel.max(1) * 0.5).astype(np.float32)               # the report draws its alarm line at 0.5
    heat = np.clip(rel * 0.5 * 255, 0, 255).astype(np.uint8).reshape(len(rows), 16, 16)
    peaks = [dict(step=it["peak_step"], score=it["score"], label=f"Unusual #{n + 1}", box=it["box"])
             for n, it in enumerate(items[:3]) if it["kind"] == "UNUSUAL"]
    return dict(curve=curve, heat=heat, end_score=float(level[np.isfinite(level)].max() / thr) if np.isfinite(level).any() else 0.0,
                end_thr=0.5, mid_thr=0.5, setup_score=0.0, items=items, peaks=sorted(peaks, key=lambda p: p["step"]),
                profile_runs=int(len(prof["good"])))
