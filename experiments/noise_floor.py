"""PLAN.md §10 next step 1: what does 'normal' look like between two GOOD runs?

    python noise_floor.py            # episodes 0-9 -> 45 good-vs-good pairs

Every hunk found between two good runs is a false alarm, so these numbers set the thresholds:
minimum hunk duration, the 'looks alike' path cost, and the patch-distance level for DIFFERENT.
"""
import itertools
import sys

import numpy as np

from spike_align import dtw, episode_frames, fingerprints, label, patch_diff, trim_idle

FPS = 10
EPISODES = range(next((int(a) for a in sys.argv[1:] if a.isdigit()), 10))


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def main():
    feats = {e: fingerprints(episode_frames(e, FPS)) for e in EPISODES}
    print("episode lengths (s):", {e: round(len(g) / FPS, 1) for e, (g, _) in feats.items()})
    if "--no-trim" not in sys.argv:
        for e, (g, p) in list(feats.items()):
            s, t = trim_idle(g)
            feats[e] = (g[s:t], p[s:t])
        print("moving part (s):     ", {e: round(len(g) / FPS, 1) for e, (g, _) in feats.items()})

    durations, costs, pdiffs, end_cuts, per_pair = [], [], [], 0, []
    for a, b in itertools.combinations(EPISODES, 2):
        (ga, pa), (gb, pb) = feats[a], feats[b]
        D = 1 - ga @ gb.T
        path = dtw(D)
        c = np.array([D[p] for p in path])
        hunks = label(path, D, alike=np.inf)          # timing only: every stretch counts
        stretch = [h[4] / FPS for h in hunks if not np.isnan(h[5])]
        end_cut = any(np.isnan(h[5]) for h in hunks)  # open end stopped early on a good run
        end_cuts += end_cut
        durations += stretch
        costs.append(c)
        pdiffs.append(patch_diff(pa, pb, path))
        per_pair.append((a, b, len(stretch), max(stretch, default=0), sum(stretch), end_cut))

    costs, pdiffs = np.concatenate(costs), np.concatenate(pdiffs)
    n = len(per_pair)
    print(f"\n{n} good-vs-good pairs at {FPS} fps")
    print(f"  stretches per pair      median {np.median([p[2] for p in per_pair]):.0f}   max {max(p[2] for p in per_pair)}")
    print(f"  stretch duration (s)    median {pct(durations, 50):.2f}   p95 {pct(durations, 95):.2f}   p99 {pct(durations, 99):.2f}   max {max(durations, default=0):.2f}")
    print(f"  longest per pair (s)    median {np.median([p[3] for p in per_pair]):.2f}   max {max(p[3] for p in per_pair):.2f}")
    print(f"  total stretch per pair  median {np.median([p[4] for p in per_pair]):.2f} s   max {max(p[4] for p in per_pair):.2f} s")
    print(f"  path cost (global)      median {pct(costs, 50):.3f}   p95 {pct(costs, 95):.3f}   p99 {pct(costs, 99):.3f}   max {costs.max():.3f}")
    print(f"  max patch distance      median {pct(pdiffs, 50):.3f}   p95 {pct(pdiffs, 95):.3f}   p99 {pct(pdiffs, 99):.3f}")
    print(f"  open end stopped early  {end_cuts} of {n} pairs (each is a false MISSING)")
    print("\nworst pairs (longest stretch):")
    for a, b, k, longest, total, cut in sorted(per_pair, key=lambda p: -p[3])[:5]:
        print(f"  ep{a} vs ep{b}: {k} stretches, longest {longest:.1f} s, total {total:.1f} s, early end {cut}")


if __name__ == "__main__":
    main()
