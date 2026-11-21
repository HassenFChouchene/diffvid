"""Spike for PLAN.md steps 2-4: can DTW line up two real robot videos?

    python spike_align.py --selftest                 # DTW + labels on synthetic data, no model
    python spike_align.py --ep 0 --ep-b 1            # good vs good: two real episodes
    python spike_align.py --ep 0 --fault slow        # B = episode 0, frames 40-60 each shown 3x
    python spike_align.py --ep 0 --fault loop        # B = episode 0, frames 40-60 replayed twice more
    python spike_align.py --ep 0 --fault abort       # B = first 60 % of episode 0 (robot stops)

Data: lerobot/svla_so101_pickplace (Apache-2.0), side camera, in data/ (see PLAN.md).
Writes out/<name>.png: the distance table with the DTW path, and the patch difference along the path.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent      # the repository folder
DS = ROOT / "data" / "svla_so101_pickplace"


# ---------------------------------------------------------------- the proven functions live in the package
from rollout_diff import core
from rollout_diff.core import dtw, fingerprints, group_hunks, label, residual_fp, trim_idle  # noqa: F401


def episode_frames(ep, fps=10, size=224, root=DS, cam="side"):
    """core.episode_frames with the old default dataset (svla_so101, side camera)."""
    return core.episode_frames(ep, fps, size=size, root=root, cam=cam)


def patch_diff(pa, pb, path):
    """Largest patch distance per matched pair (same patch position).
    ponytail: same-position patches only; add the small-neighbourhood search when the camera may move."""
    return np.array([float((1 - (pa[i] * pb[j]).sum(-1)).max()) for i, j in path])


# ---------------------------------------------------------------- faults (edited B, exact copies: too easy, sanity only)
def fault_index(n, kind):
    if kind == "slow":
        return list(range(40)) + [k for k in range(40, 61) for _ in range(3)] + list(range(61, n))
    if kind == "loop":
        return list(range(61)) + list(range(40, 61)) * 2 + list(range(61, n))
    if kind == "abort":
        return list(range(int(0.6 * n)))
    return list(range(n))


# ---------------------------------------------------------------- self-check
def selftest():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 16))
    a /= np.linalg.norm(a, axis=1, keepdims=True)

    def run(idx):
        b = a[idx]
        D = 1 - a @ b.T
        return label(dtw(D), D, alike=0.05)

    h = run(list(range(20)) + [k for k in range(20, 30) for _ in range(3)] + list(range(30, 50)))
    assert [(x[0], x[2], x[3], x[4]) for x in h] == [("SLOWER", 20, 29, 20)], h
    h = run(list(range(30)) + list(range(20, 30)) + list(range(30, 50)))
    assert len(h) == 1 and h[0][0] == "EXTRA" and h[0][4] == 10, h
    h = run(list(range(30)))
    assert h == [("MISSING", "A", 30, 49, 20, h[0][5])], h
    h = run(list(range(50)))
    assert h == [], h
    still = np.repeat(a[:1], 5, axis=0)
    g = np.concatenate([still, a[1:11], np.repeat(a[11:12], 5, axis=0)])
    assert trim_idle(g) == (4, 16), trim_idle(g)

    def items(idx):                                    # the report's grouping on top of the labels
        b = a[idx]
        D = 1 - a @ b.T
        path = dtw(D)
        return [(it["kind"], it["a"], it.get("slower"), it.get("extra"), it["frames"])
                for it in group_hunks(label(path, D, alike=0.05), path)]

    # a slowdown and a repeat close together become ONE 'more time' item with both parts
    assert items(list(range(20)) + [20, 20, 20, 21, 21, 21] + list(range(22, 30)) + list(range(25, 30))
                 + list(range(30, 50))) == [("MORE TIME", [20, 25], 4, 5, 9)], "grouping"
    assert items(list(range(30))) == [("ENDS EARLY", [30, 49], None, None, 20)], "ends early"
    print("selftest OK: SLOWER, EXTRA, MISSING (early end), SAME, idle trimming and per-step grouping")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=0)
    ap.add_argument("--ep-b", type=int)
    ap.add_argument("--fault", choices=["none", "slow", "loop", "abort"], default="none")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--root", default=str(DS), help="LeRobot v3 dataset folder of run A")
    ap.add_argument("--root-b", help="dataset folder of run B (default: the same as A)")
    ap.add_argument("--cam", default="side", help="camera name, e.g. side, top")
    ap.add_argument("--alike", type=float, help="path cost below which frames 'look alike' (default: crude guess)")
    ap.add_argument("--fp", choices=["global", "residual"], default="global",
                    help="global: DINOv2 global token; residual: patch tokens minus the static scene")
    ap.add_argument("--idle", type=float, help="still-frame threshold (default 0.02 global, 0.03 residual)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    root_b = args.root_b or args.root

    fa = episode_frames(args.ep, args.fps, root=args.root, cam=args.cam)
    fb = episode_frames(args.ep_b, args.fps, root=root_b, cam=args.cam) if args.ep_b is not None else fa
    ga, pa = fingerprints(fa)
    gb, pb = fingerprints(fb) if args.ep_b is not None else (ga, pa)
    idx = fault_index(len(gb), args.fault)
    fb, gb, pb = fb[idx], gb[idx], pb[idx]
    if args.fp == "residual":
        ga, gb = residual_fp(pa, pb)
    idle = args.idle or (0.03 if args.fp == "residual" else 0.02)
    na, nb = len(ga), len(gb)
    lag = max(1, args.fps // 10)
    sa, ea = trim_idle(ga, thr=idle, lag=lag)
    sb, eb = trim_idle(gb, thr=idle, lag=lag)
    fa, ga, pa, fb, gb, pb = fa[sa:ea], ga[sa:ea], pa[sa:ea], fb[sb:eb], gb[sb:eb], pb[sb:eb]

    D = 1 - ga @ gb.T
    path = dtw(D)
    costs = np.array([D[p] for p in path])
    alike = args.alike or 3 * float(np.median(costs)) + 1e-3   # ponytail: crude default; real level from good runs
    hunks = label(path, D, alike)
    pdiff = patch_diff(pa, pb, path)

    tag = lambda r: "" if Path(r) == DS else Path(r).name + "_"
    name = f"{tag(args.root)}ep{args.ep}_vs_" + (f"{tag(root_b)}ep{args.ep_b}" if args.ep_b is not None else f"{args.fault}")
    print(f"{name}: A {na} frames, B {nb} frames @ {args.fps} fps, path {len(path)} pairs")
    print(f"  still frames trimmed: A {sa / args.fps:.1f} s start + {(na - ea) / args.fps:.1f} s end,"
          f" B {sb / args.fps:.1f} s start + {(nb - eb) / args.fps:.1f} s end")
    print(f"  path cost median {np.median(costs):.4f}  max {costs.max():.4f}  'alike' below {alike:.4f}")
    print(f"  patch diff along path: median {np.median(pdiff):.3f}  max {pdiff.max():.3f}")
    for kind, ax, k0, k1, extra, cost in hunks:
        off = sa if ax == "A" else sb                    # back to frame numbers of the untrimmed video
        k0, k1 = k0 + off, k1 + off
        t = lambda k: f"{k / args.fps:5.1f} s"
        print(f"  {kind:8s} {ax} frames {k0}-{k1} ({t(k0)} - {t(k1)})  {extra / args.fps:+.1f} s  cost {cost:.4f}")
    if not hunks:
        print("  no stretches: SAME timing")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
    im = ax1.imshow(D, cmap="viridis", aspect="auto")
    ax1.plot([j for _, j in path], [i for i, _ in path], "r-", lw=1.2)
    ax1.set_xlabel("B frame")
    ax1.set_ylabel("A frame")
    ax1.set_title(f"{name}: distance table + DTW path")
    fig.colorbar(im, ax=ax1, label="1 - cosine (global token)")
    ax2.plot(costs, label="global distance on path")
    ax2.plot(pdiff, label="max patch distance on path")
    ax2.set_xlabel("step along the path")
    ax2.legend()
    ax2.set_title("where the matched pictures differ")
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=110)
    print(f"  wrote out/{name}.png")
    if hunks:
        cv2.imwrite(str(out / f"{name}_hunks.png"), hunk_strips(fa, fb, path, hunks, args.fps, sa, sb))
        print(f"  wrote out/{name}_hunks.png (frames of each hunk, to check by eye)")


def hunk_strips(fa, fb, path, hunks, fps, sa, sb, tile=96, per_side=6):
    """One row per hunk: a few frames of A | a few frames of B for the same stretch of the path."""
    rows = []
    for kind, ax, k0, k1, _, cost in hunks[:8]:
        if np.isnan(cost):                                   # MISSING after B's early end
            ar, br = range(k0, k1 + 1), range(0)
        elif ax == "A":
            br = [j for i, j in path if k0 <= i <= k1]
            ar, br = range(k0, k1 + 1), range(min(br), max(br) + 1)
        else:
            ar = [i for i, j in path if k0 <= j <= k1]
            ar, br = range(min(ar), max(ar) + 1), range(k0, k1 + 1)

        def tiles(frames, r):
            pick = [r[i] for i in np.linspace(0, len(r) - 1, min(per_side, len(r))).astype(int)] if len(r) else []
            t = [cv2.resize(cv2.cvtColor(frames[k], cv2.COLOR_RGB2BGR), (tile, tile)) for k in pick]
            return t + [np.full((tile, tile, 3), 255, np.uint8)] * (per_side - len(t))

        head = np.full((tile, 150, 3), 255, np.uint8)
        a_t = f"A {(ar[0] + sa) / fps:.1f}-{(ar[-1] + sa) / fps:.1f}s" if len(ar) else "A -"
        b_t = f"B {(br[0] + sb) / fps:.1f}-{(br[-1] + sb) / fps:.1f}s" if len(br) else "B ended"
        for y, text in ((22, kind), (48, a_t), (72, b_t)):
            cv2.putText(head, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
        gap = np.full((tile, 8, 3), 0, np.uint8)
        rows.append(np.hstack([head, *tiles(fa, ar), gap, *tiles(fb, br)]))
    return np.vstack(rows)


if __name__ == "__main__":
    main()
