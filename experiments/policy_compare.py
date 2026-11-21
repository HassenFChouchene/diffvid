"""Policy v1 vs v2 on real SmolVLA evaluation runs: "turn the left toggle switch up" (busybox),
checkpoint 10 000 vs checkpoint 20 000, all recorded on 27 Oct 2026, top camera.

    python policy_compare.py

Data: villekuosmanen/eval_busybox_left_toggle_up_smolvla_busybox_multitask_checkpoint_* (Apache-2.0),
in data/bb/b0..b5 (see SOURCE.txt in each). There are no success labels, so the reference is a short
run that is ASSUMED to be a clean success, and the 'looks alike' level comes from short runs (<= 8 s,
also assumed good): p99 path cost over 28 pairs = 0.80.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from spike_align import dtw, episode_frames, fingerprints, label, trim_idle

ROOT = Path(__file__).resolve().parent.parent      # the repository folder
SESSIONS = {"b0": "20k", "b1": "20k", "b2": "20k", "b3": "10k", "b4": "10k", "b5": "10k"}
REF = ("b1", 7)                     # 7.4 s, the median length of the short assumed-good runs
ALIKE = 0.80
FPS = 10
CACHE = ROOT / "data" / "cache"


def pooled(s, e):
    """Patch tokens pooled 2x2 -> (frames, 64, 384), cached as float16."""
    f = CACHE / f"bb_{s}_ep{e}_fps{FPS}.npy"
    if not f.exists():
        _, p = fingerprints(episode_frames(e, FPS, root=ROOT / "data/bb" / s, cam="top"))
        p = p.reshape(len(p), 8, 2, 8, 2, -1).mean((2, 4)).reshape(len(p), 64, -1)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(f, p.astype(np.float16))
    return np.load(f).astype(np.float32)


def main():
    runs = [(s, e) for s in SESSIONS
            for e in range(len(pd.read_parquet(ROOT / f"data/bb/{s}/meta/episodes/chunk-000/file-000.parquet")))]
    P = {k: pooled(*k) for k in runs}
    static = np.median(np.concatenate([p[::4] for p in P.values()]), 0)     # the scene without the robot

    def fp(p):
        r = (p - static).reshape(len(p), -1)
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        s, t = trim_idle(r, thr=0.03)
        return r[s:t]

    ref = fp(P[REF])
    rows = []
    for k in runs:
        if k == REF:
            continue
        g = fp(P[k])
        D = 1 - ref @ g.T
        hunks = label(dtw(D), D, ALIKE)
        sec = lambda kind: sum(h[4] for h in hunks if h[0] == kind) / FPS
        rows.append(dict(session=k[0], ep=k[1], ckpt=SESSIONS[k[0]], length=len(P[k]) / FPS,
                         EXTRA=sec("EXTRA"), SLOWER=sec("SLOWER"), FASTER=sec("FASTER"),
                         MISSING=sec("MISSING"), ends_early=any(np.isnan(h[5]) for h in hunks)))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(f"reference {REF[0]} ep{REF[1]} ({len(P[REF]) / FPS:.1f} s), 'alike' below {ALIKE}, {len(df)} runs\n")
    print(df.sort_values(["ckpt", "length"]).to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print("\nper checkpoint (median over runs; 'share' = runs with at least 1 s of that label):")
    for ck, d in df.groupby("ckpt"):
        print(f"  checkpoint {ck}: {len(d)} runs, length {d.length.median():.1f} s, "
              f"EXTRA {d.EXTRA.median():.1f} s (share {np.mean(d.EXTRA >= 1):.0%}), "
              f"SLOWER {d.SLOWER.median():.1f} s (share {np.mean(d.SLOWER >= 1):.0%}), "
              f"ends early {d.ends_early.sum()} runs")
    df.to_csv(ROOT / "out" / "policy_compare.csv", index=False)
    print("\nwrote out/policy_compare.csv")


if __name__ == "__main__":
    main()
