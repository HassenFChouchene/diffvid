"""Third dataset: anuma/so101_tray_red (Apache-2.0), "pick up the red cube and place it in the tray",
SO-101, fixed overhead camera, 50 human-teleoperated runs; plus fail2_ / fail3_so101_tray_red (same task,
but a blue distractor cube and other tray positions; the red cube still ends in the tray).

    python experiments/tray_eval.py [--fp global|residual]

1. Calibrate on the even-numbered runs (reference = the median-length one), nothing else.
2. Unseen odd-numbered runs: must PASS (false alarms).
3. The same unseen runs with a smooth slowdown planted in the middle (1.5 s piece stretched by +1/+2/+3 s):
   must FAIL with a SLOW STEP or MORE TIME item that overlaps the planted piece.
4. Changed-scene runs (fail2, fail3): how many are flagged.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rollout_diff.core import calibrate, check_floor, compare, episode_frames
from rollout_diff.report import summary

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "tray"
FPS = 10


def runs(name):
    return len(pd.read_parquet(DATA / name / "meta/episodes/chunk-000/file-000.parquet"))


def load(name, e):
    return episode_frames(e, FPS, size=224, root=DATA / name, cam="overhead")


def slowed(frames, seconds):
    """A 1.5 s piece in the middle played slower so that it lasts `seconds` longer. Returns (frames, piece)."""
    n = round(1.5 * FPS)
    a = len(frames) // 2 - n // 2
    idx = np.round(np.linspace(a, a + n - 1, n + round(seconds * FPS))).astype(int)
    return frames[np.r_[0:a, idx, a + n:len(frames)]], (a, a + n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp", choices=["global", "residual"], default="global")
    args = ap.parse_args()

    good = "so101_tray_red"
    frames = {e: load(good, e) for e in range(runs(good))}
    cal = [e for e in frames if e % 2 == 0]
    ref = sorted(cal, key=lambda e: len(frames[e]))[len(cal) // 2]
    cal = [e for e in cal if e != ref]
    test = [e for e in frames if e % 2 == 1]
    print(f"{args.fp} fingerprint; reference run {ref} ({len(frames[ref]) / FPS:.1f} s); "
          f"calibration {len(cal)} runs, test {len(test)} unseen runs")
    floor = calibrate(frames[ref], [frames[e] for e in cal], fps=FPS, fp=args.fp, log=lambda *_: None)
    print(f"  looks alike below {floor['alike']:.3f}; timing spread (median) "
          + ", ".join(f"{s['seconds']} s: {np.nanmedian(s['spread']):.2f} s" for s in floor["timing"]))

    def verdict(fb):
        res = compare(frames[ref], fb, fps=FPS, fp=args.fp, alike=floor["alike"])
        items = check_floor(res, floor)
        shown, v = summary(res, 1.0, items)
        return v, shown, res

    fails = []
    for e in test:
        v, shown, _ = verdict(frames[e])
        if v == "FAIL":
            fails.append(e)
            print(f"    run {e} ({len(frames[e]) / FPS:.1f} s): {shown[0]['kind']} {shown[0]['text']}")
    print(f"\n  unseen good runs flagged: {len(fails)} of {len(test)}  {fails if fails else ''}")

    print("\n  planted slowdown | caught | at the right place")
    for s in (1.0, 2.0, 3.0):
        caught = right = 0
        for e in test:
            fb, (a, b) = slowed(frames[e], s)
            v, shown, res = verdict(fb)
            if v != "FAIL":
                continue
            caught += 1
            sb = res["trim_b"][0]
            for it in shown:                       # does a flagged item cover the planted piece in B's time?
                if it["kind"] == "SLOW STEP":
                    js = [j + sb for i, j in res["path"] if it["a"][0] <= i + res["trim_a"][0] <= it["a"][1]]
                elif it["kind"] == "MORE TIME" and it.get("b"):
                    js = list(range(it["b"][0] + sb, it["b"][1] + sb + 1))
                else:
                    continue
                if js and min(js) <= a + round(s * FPS) + (b - a) and max(js) >= a:
                    right += 1
                    break
        print(f"     +{s:.0f} s          | {caught:2d}/{len(test)}  | {right:2d}/{len(test)}")

    for name in ("fail2_so101_tray_red", "fail3_so101_tray_red"):
        n = runs(name)
        flagged = sum(verdict(load(name, e))[0] == "FAIL" for e in range(n))
        print(f"\n  changed scene ({name}): flagged {flagged} of {n}")


if __name__ == "__main__":
    main()
