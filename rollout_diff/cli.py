"""rollout-diff: compare two videos of the same robot job.

    rollout-diff good.mp4 new.mp4 --out report.html
    rollout-diff data/bb/b1#7 data/bb/b2#5 --cam top --fp residual --out report.html --json diff.json

    rollout-diff calibrate REF GOOD1 GOOD2 GOOD3 ... --out floor.json [--cam top --fp residual]
    rollout-diff REF NEW --floor floor.json --out report.html [--end-check]

A run is a video file or a LeRobot v3 dataset folder with '#episode'. Exit code 0 = PASS, 1 = FAIL.
"""
import argparse
import json
import sys

import numpy as np

from .core import calibrate, check_floor, compare, load_run
from .report import summary, write_html


def _common(ap):
    ap.add_argument("--cam", default="side", help="camera name for LeRobot folders (e.g. side, top)")
    ap.add_argument("--fp", choices=["global", "residual"], default="global",
                    help="global: whole-image fingerprint; residual: ignore the static scene (robot small in view)")
    ap.add_argument("--fps", type=int, default=10)


def main_calibrate(argv):
    ap = argparse.ArgumentParser(prog="rollout-diff calibrate",
                                 description="Learn what 'normal' looks like from good runs of the same job.")
    ap.add_argument("ref", help="reference run (later used as A)")
    ap.add_argument("good", nargs="+", help="at least 3 more good runs")
    _common(ap)
    ap.add_argument("--out", required=True, help="write the calibration (JSON) here")
    args = ap.parse_args(argv)

    print(f"calibrating on {len(args.good)} good runs against {args.ref}")
    fa = load_run(args.ref, args.fps, args.cam)
    good = [load_run(g, args.fps, args.cam) for g in args.good]
    floor = calibrate(fa, good, fps=args.fps, fp=args.fp)
    floor.update(ref=args.ref, cam=args.cam, good_runs=args.good)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(floor, fh)
    print(f"looks alike below {floor['alike']:.3f} (p99 path cost)")
    for sc in floor["timing"]:
        print(f"timing, {sc['seconds']} s windows: normal spread median {np.nanmedian(sc['spread']):.2f} s, "
              f"alarm above z {sc['thr']:.1f}")
    print(f"end state (experimental): good runs up to {max(floor['end']['good']):.3f} "
          f"-> differs above {floor['end']['thr']:.3f}")
    print(f"wrote {args.out}")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "calibrate":
        return main_calibrate(argv[1:])
    ap = argparse.ArgumentParser(prog="rollout-diff", description="Compare two videos of the same robot job.")
    ap.add_argument("a", help="reference run: video file or LeRobot folder#episode")
    ap.add_argument("b", help="run to check")
    _common(ap)
    ap.add_argument("--floor", help="calibration from 'rollout-diff calibrate' (sets --cam/--fp/--fps/--alike)")
    ap.add_argument("--end-check", action="store_true",
                    help="experimental: also check B's final view on the task patches (needs --floor; "
                         "only meaningful when the robot returns to its start pose)")
    ap.add_argument("--alike", type=float, help="cost below which matched frames look alike (default per --fp)")
    ap.add_argument("--idle", type=float, help="still-frame threshold (default per --fp)")
    ap.add_argument("--object", help="also check where this object ends, e.g. 'cube' (name it simply; "
                                     "leave out the colour if it varies between runs)")
    ap.add_argument("--target", help="where the object should end, e.g. 'basket': then B passes when the object ends "
                                     "inside it, like in A, even if the target stands elsewhere in the picture")
    ap.add_argument("--object-tol", type=float, default=3.0,
                    help="the object may end this many object sizes away from where it ends in A (default 3)")
    ap.add_argument("--min", type=float, default=1.0, help="hide items shorter than this many seconds")
    ap.add_argument("--out", help="write an HTML report here")
    ap.add_argument("--json", help="write the items as JSON here")
    args = ap.parse_args(argv)

    floor = None
    if args.floor:
        floor = json.load(open(args.floor, encoding="utf-8"))
        args.cam, args.fp, args.fps = floor["cam"], floor["fp"], floor["fps"]
        args.alike = args.alike or floor["alike"]
        if args.a != floor["ref"]:
            print(f"note: the calibration was made with reference {floor['ref']}, not {args.a}")

    fa = load_run(args.a, args.fps, args.cam)
    fb = load_run(args.b, args.fps, args.cam)
    res = compare(fa, fb, fps=args.fps, fp=args.fp, alike=args.alike, idle=args.idle)
    floor_items = check_floor(res, floor, args.end_check) if floor else None
    obj_items, notes = None, []
    if args.object:
        from .objects import draw, object_items
        print(f"looking for '{args.object}' in both runs (about 0.5 s per checked frame on a laptop GPU) ...")
        msgs = []
        obj_items, ta, tb, _ = object_items(fa, fb, args.object, fps=args.fps, tol=args.object_tol,
                                            target=args.target, log=msgs.append)
        fa, fb = draw(fa, ta), draw(fb, tb)              # boxes in the report
        notes += msgs
        if not obj_items and not any("skipped" in m for m in msgs):
            notes.append(f"object check passed: {args.object} ends "
                         + (f"inside the {args.target}, like in A" if args.target else "where it ends in A"))
    shown, verdict = summary(res, args.min, floor_items, obj_items)
    if verdict == "FAIL" and not floor and not any(it["kind"] == "OBJECT" for it in shown):
        notes.append(f"failed on timing only: without a calibration (--floor), any step {args.min:g} s or more "
                     "slower, skipped or cut short fails, and good runs of one job often differ that much. "
                     "Learn what is normal with 'rollout-diff calibrate' on good runs")

    print(f"rollout-diff  A {args.a} ({len(fa) / args.fps:.1f} s)  B {args.b} ({len(fb) / args.fps:.1f} s)")
    for it in shown:
        print(f"  {it['kind']:11s} {it['text']}")
    if not shown:
        print(f"  no differences of {args.min:g} s or more")
    print(f"Result: {verdict}")
    for n in notes:
        print(f"  note: {n}")
    note = " · ".join(([f"calibrated on {floor['runs']} good runs"] if floor else []) + notes)
    if args.out:
        write_html(res, fa, fb, args.out, args.a, args.b, args.min, floor_items, note, obj_items)
        print(f"wrote {args.out}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(dict(a=args.a, b=args.b, verdict=verdict, fps=args.fps, fp=args.fp, alike=res["alike"],
                           trim_a=res["trim_a"], trim_b=res["trim_b"], items=shown,
                           all_items=res["items"]), fh, indent=1, default=float)
        print(f"wrote {args.json}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
