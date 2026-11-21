"""PLAN.md next step 1: a per-step noise floor ("how long does each step normally take?").

    python step_floor.py                                  # 10 fps, 20 calibration runs, 1 s windows
    python step_floor.py --cal 40 --scales 1,2,3          # 40 runs, windows of 1, 2 and 3 s
    python step_floor.py --cal 40 --scales 1,2,3 --fps 30

Reference R = the calibration run with the median moving length. Every other run is aligned to R,
and for every window of R we read how long that run needed. Good runs give the normal band per
window; a run is SLOWER where it needs clearly more time than the band, at any window size.

Honest split:
  calibration  good episodes 0 .. cal-1       -> band per window + one threshold per window size
                                                 (leave-one-out on these runs only)
  test         the next 10 good episodes      -> must PASS (false alarms)
               the same 10 with a smooth slowdown added in the middle -> must be found
"""
import argparse
from pathlib import Path

import numpy as np

from spike_align import dtw, episode_frames, fingerprints, trim_idle

SLOWDOWNS = (0.3, 0.5, 1.0, 2.0)    # seconds added
MIN_EXTRA = 0.2                     # s; ponytail: fixed guard under the robust z test, tune per robot
CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"


def load(e, fps):
    """Global fingerprints of the moving part of episode e (cached per fps)."""
    f = CACHE / f"ep{e}_fps{fps}.npy"
    if f.exists():
        g = np.load(f)
    else:
        g, _ = fingerprints(episode_frames(e, fps))
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(f, g)
    s, t = trim_idle(g, lag=max(1, fps // 10))
    return g[s:t]


def warp(ref, g, fps):
    """For every reference frame: the time (s) in g when it happens (mean of the matched frames).
    Reference frames after an early end of g get NaN."""
    total, count = np.zeros(len(ref)), np.zeros(len(ref))
    for i, j in dtw(1 - ref @ g.T):
        total[i] += j
        count[i] += 1
    t = np.full(len(ref), np.nan)
    t[count > 0] = total[count > 0] / count[count > 0] / fps
    return t


def durations(t, w):
    return t[w:] - t[:-w]           # how long g needs for each window of w reference frames


def band(D, fps):
    """Per-window median and robust spread over good runs (rows of D)."""
    med = np.nanmedian(D, 0)
    spread = 1.4826 * np.nanmedian(np.abs(D - med), 0)
    return med, np.maximum(spread, 1 / fps)       # below one frame the timing cannot be measured


def paced(D):
    """Remove each run's overall pace: rows of D divided by their median ratio to the typical run.
    The median ignores one local slowdown, so a local slowdown stays visible after this."""
    med0 = np.nanmedian(D, 0)
    pace = np.nanmedian(D / med0, axis=1)
    return D / pace[:, None], pace, med0


def worst(d, med, spread):
    """Largest robust z of extra time over all windows: (z, extra seconds, window index)."""
    excess = d - med
    z = np.where(excess >= MIN_EXTRA, excess / spread, 0.0)
    k = int(np.nanargmax(z))
    return float(z[k]), float(excess[k]), k


def slow_down(g, seconds, fps):
    """Smooth slow motion: a 1.5 s piece in the middle is stretched by `seconds`. Returns (g', piece)."""
    n = round(1.5 * fps)
    a = len(g) // 2 - n // 2
    b = a + n
    idx = np.round(np.linspace(a, b - 1, n + round(seconds * fps))).astype(int)
    return g[np.r_[0:a, idx, b:len(g)]], (a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--cal", type=int, default=20)
    ap.add_argument("--scales", default="1")
    ap.add_argument("--split", choices=["block", "interleave"], default="block",
                    help="block: test = the 10 episodes after the calibration ones; "
                         "interleave: test = episodes 2, 7, 12 .. 47, calibration = the other 40")
    ap.add_argument("--pace", action="store_true", help="remove each run's overall pace before comparing")
    ap.add_argument("--lenient", type=int, default=0,
                    help="ignore the k most hesitant good runs when setting the alarm threshold")
    args = ap.parse_args()
    fps = args.fps
    W = [round(float(s) * fps) for s in args.scales.split(",")]
    if args.split == "interleave":
        CAL, TEST = [e for e in range(50) if e % 5 != 2], [e for e in range(50) if e % 5 == 2]
    else:
        CAL, TEST = list(range(0, args.cal)), list(range(args.cal, args.cal + 10))

    runs = {e: load(e, fps) for e in [*CAL, *TEST]}
    by_len = sorted(CAL, key=lambda e: len(runs[e]))
    R = by_len[len(by_len) // 2]
    ref = runs[R]
    cal = [e for e in CAL if e != R]
    T = {e: warp(ref, runs[e], fps) for e in [*cal, *TEST]}
    print(f"{fps} fps, windows {args.scales} s, split {args.split}, pace removed: {args.pace}, "
          f"reference episode {R} ({len(ref) / fps:.1f} s moving), calibration {len(cal)} runs, test {TEST}")

    def prep(rows, d):
        """Band from good runs (rows) and the run d, both with the overall pace removed if asked."""
        rows = np.stack(rows)
        if not args.pace:
            return band(rows, fps), d, 1.0
        rows_n, _, med0 = paced(rows)
        p = float(np.nanmedian(d / med0))
        return band(rows_n, fps), d / p, p

    scales = []                      # per window size: (w, threshold, good-run durations)
    for w in W:
        D = {e: durations(T[e], w) for e in cal}
        loo = []
        for e in cal:
            (med, spread), dn, _ = prep([D[c] for c in cal if c != e], D[e])
            loo.append(worst(dn, med, spread)[0])
        (med, spread), _, _ = prep(list(D.values()), D[cal[0]])
        Z = 1.1 * sorted(loo)[-(args.lenient + 1)]
        scales.append((w, Z, [D[c] for c in cal]))
        print(f"  {w / fps:.0f} s windows: normal spread median {np.median(spread):.2f} s, "
              f"leave-one-out z median {np.median(loo):.1f} max {max(loo):.1f} -> alarm above {Z:.1f}")

    def check(t):
        """Worst window over all sizes, measured against each size's own threshold.
        Returns (z / threshold, extra seconds, window index, window size, pace)."""
        best = None
        for w, Z, rows in scales:
            (med, spread), dn, p = prep(rows, durations(t, w))
            z, extra, k = worst(dn, med, spread)
            if best is None or z / Z > best[0]:
                best = (z / Z, extra * p, k, w, p)
        return best                  # flagged when best[0] > 1

    res = {e: check(T[e]) for e in TEST}
    fa = [e for e in TEST if res[e][0] > 1]
    print(f"\n  unseen good runs flagged SLOWER: {len(fa)} of {len(TEST)}  {fa if fa else ''}")
    if args.pace:
        print("  their overall pace (1.00 = typical):", {e: round(res[e][4], 2) for e in TEST})
    print("\n  slowdown added | found | at the right place | measured extra (median) | window that fired")
    for s in SLOWDOWNS:
        found = right = 0
        measured, sizes = [], []
        for e in TEST:
            g2, (a, b) = slow_down(runs[e], s, fps)
            ratio, extra, k, w, _ = check(warp(ref, g2, fps))
            if ratio <= 1:
                continue
            found += 1
            measured.append(extra)
            sizes.append(f"{w / fps:.0f}")
            piece = np.flatnonzero((T[e] * fps >= a) & (T[e] * fps < b))   # reference frames of the piece
            right += len(piece) > 0 and k <= piece.max() and k + w > piece.min()
        m = f"{np.median(measured):+.2f} s" if measured else "-"
        print(f"     +{s:.1f} s      | {found:2d}/10 | {right:2d}/10            | {m:>8}                | "
              f"{','.join(sizes) if sizes else '-'}")


if __name__ == "__main__":
    main()
