"""Make the README animation: run A and run B side by side, walked along the alignment.

    python examples/make_demo_gif.py "data/bb/b1#7" "data/bb/b2#5" --cam top --fp residual --out docs/demo.gif
    python examples/make_demo_gif.py data/spin/mp4_clean/ok_00.mp4 data/spin/mp4_clean/fail_01.mp4 --world-diff \\
        --out docs/world_spin_dropped.gif          # what changed in the world: boxes on A and B, plain words below
"""
import argparse
import re

import cv2
import numpy as np
from PIL import Image

from rollout_diff.core import compare, load_run
from rollout_diff.report import COLORS, _steps, summary

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--cam", default="side")
ap.add_argument("--fp", default="global")
ap.add_argument("--fps", type=int, default=10)
ap.add_argument("--frames", type=int, default=70, help="frames in the GIF")
ap.add_argument("--width", type=int, default=320, help="width of each run's picture")
ap.add_argument("--alike", type=float, help="'looks alike' level (default per --fp)")
ap.add_argument("--min", type=float, default=1.0, help="hide items shorter than this many seconds")
ap.add_argument("--object", help="also run the object check for this object and draw its box")
ap.add_argument("--target", help="where the object should end (see rollout-diff --target)")
ap.add_argument("--world-diff", action="store_true",
                help="draw what changed in the world instead of timing: missing / extra / wrong place / lost from view")
ap.add_argument("--also", nargs="*", default=[], help="with --world-diff: more good runs to compare B with")
ap.add_argument("--out", default="docs/demo.gif")
args = ap.parse_args()

LABEL_B = {"OBJECT LOST": "lost from view", "MISSING OUTCOME": "missing", "EXTRA CHANGE": "extra",
           "WRONG PLACE": "wrong place", "SAME OUTCOME": "same, moved"}
LABEL_A = {"MISSING OUTCOME": "result in A", "WRONG PLACE": "A's spot", "SAME OUTCOME": "same, moved"}   # A gets a box
                                                                                   # only where A has something


def plain(it):
    """One short line in plain words for a world-diff item."""
    d, k = it["detail"], it["kind"]
    num = lambda pat: (re.search(pat, d) or [None, None])[1]
    if k == "OBJECT LOST":
        return f"the followed object is no longer seen after B {num(r'lost from view at ([0-9.]+) s')} s"
    if k == "MISSING OUTCOME":
        return "the change A made here never happens in B"
    if k == "EXTRA CHANGE":
        t = num(r"starts around B ([0-9.]+) s")
        return "something new appears in B" + (f" at {t} s" if t else "")
    if k == "WRONG PLACE":
        return "same kind of change, but on a different spot"
    if k == "MID-RUN DIFF":
        return f"object leaves its spot at B {num(r'leaves its spot at ([0-9.]+) s')} s: followed by SAM 2.1"
    if k == "SAME OUTCOME":
        p = num(r"shifted ([0-9]+)%")
        return f"same result, {p} % of the picture apart: not a difference" if p else "same result: not a difference"
    return d


def draw_box(im, box, color, label, below=False):
    h, w = im.shape[:2]
    x0, y0, x1, y1 = (int(v * s) for v, s in zip(box, (w, h, w, h)))
    cv2.rectangle(im, (x0, y0), (x1, y1), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    ty = y1 + th + 6 if below or y0 <= th + 8 else y0 - 4
    cv2.rectangle(im, (x0, ty - th - 4), (x0 + tw + 6, ty + 3), color, -1)
    cv2.putText(im, label, (x0 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


fa, fb = load_run(args.a, args.fps, args.cam), load_run(args.b, args.fps, args.cam)
res = compare(fa, fb, fps=args.fps, fp=args.fp, alike=args.alike, **({"spatial": False} if args.world_diff else {}))
world = []
if args.world_diff:
    from rollout_diff.world_diff import spot_world
    res["spatial"] = spot_world(fa, fb, res, goods=[load_run(g, args.fps, args.cam) for g in args.also])
    world = sorted((it for it in res["spatial"]["items"]
                    if not it["info"] or it["kind"] == "SAME OUTCOME" or it.get("track")),
                   key=lambda it: (it["info"], it["step"]))
    for it in world:
        print(f"  {it['kind']:15s} {plain(it)}")
obj_items = None
if args.object:
    from rollout_diff.objects import draw, object_items
    obj_items, ta, tb, _ = object_items(fa, fb, args.object, fps=args.fps, target=args.target)
    fa, fb = draw(fa, ta), draw(fb, tb)
shown, verdict = summary(res, args.min, None, obj_items)
shown = sorted(shown, key=lambda it: it["kind"] != "OBJECT")         # the object item first, if any
(sa, _), (sb, _) = res["trim_a"], res["trim_b"]
path, W = res["path"], args.width
hexbgr = lambda h: tuple(int(h[k:k + 2], 16) for k in (5, 3, 1))
if args.world_diff:
    bars = [((it["step"], it["end_step"]), COLORS[it["kind"]]) for it in world if not it["info"]]
else:
    bars = [(_steps(it, path, sa, sb), COLORS[it["kind"]]) for it in shown]

tracked = [it for it in world if it.get("track")]
steps = set(np.linspace(0, len(path) - 1, args.frames).astype(int))
for it in tracked:                                              # slow motion: every frame of the first 1.5 s of motion
    lo, hi = it["left_frame"] - 2, min(it["lost_frame"], it["left_frame"] + int(1.5 * args.fps))
    steps |= {s for s, (_, j) in enumerate(path) if lo <= j + sb <= hi}

images = []
for s in sorted(steps):
    i, j = path[s]
    tiles = []
    for f, k, off, name in ((fa, i, sa, "A"), (fb, j, sb, "B")):
        im = cv2.cvtColor(f[k + off], cv2.COLOR_RGB2BGR)
        im = cv2.resize(im, (W, round(im.shape[0] * W / im.shape[1])))
        cv2.putText(im, f"{name} {(k + off) / args.fps:.1f} s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        for it in world:                                        # each difference appears once the walk reaches it
            label = (LABEL_B if name == "B" else LABEL_A).get(it["kind"])
            box = it.get("box" if name == "B" else "box_a")
            if label and box and s >= (it["end_step"] if it["kind"] == "OBJECT LOST" else it["step"]):
                draw_box(im, box, hexbgr(COLORS[it["kind"]]), label)
        for it in tracked if name == "B" else ():               # the SAM 2.1 track, frame by frame
            bf = k + off
            end = min(it["lost_frame"], it["left_frame"] + int(1.5 * args.fps))   # the fall; then the result boxes
            if it["left_frame"] - 2 <= bf <= end and bf < len(it["track"]) and it["track"][bf]:
                draw_box(im, it["track"][bf], (233, 165, 14), "tracked", below=True)
        tiles.append(im)
    top = np.hstack([tiles[0], np.full((tiles[0].shape[0], 6, 3), 255, np.uint8), tiles[1]])
    bar = np.full((44, top.shape[1], 3), 245, np.uint8)
    for (s0, s1), color in bars:
        x0, x1 = (int(top.shape[1] * v / (len(path) - 1)) for v in (s0, s1))
        cv2.rectangle(bar, (x0, 6), (max(x1, x0 + 3), 18), hexbgr(color), -1)
    x = int(top.shape[1] * s / (len(path) - 1))
    cv2.line(bar, (x, 2), (x, 22), (0, 0, 0), 2)
    if args.world_diff:                                         # the latest difference reached, in plain words
        seen = [it for it in world if s >= it["step"]]
        seen = [it for it in seen if not it["info"]] or seen     # a real difference before an information item
        text = (f"{seen[-1]['kind']}: {plain(seen[-1])}" if seen else
                "watching what each run changes in the world ..." if world else "no differences in the world")
    else:
        text = shown[0]["text"].replace(" object sizes away from where it ends in A", " sizes from A's end")             .replace(" (in A it ends inside)", "") if shown else ""
        short = re.split(r" \(|, ", text)[0]                 # "+3.0 s at A 1.7-2.2 s"
        text = f"{verdict}: {shown[0]['kind']} {short}" if shown else f"{verdict}: no differences"
    cv2.putText(bar, text, (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1)
    images.append(Image.fromarray(cv2.cvtColor(np.vstack([top, bar]), cv2.COLOR_BGR2RGB)))
hold = [120] * (len(images) - 1) + [2500]                       # pause on the last frame so the result can be read
images[0].save(args.out, save_all=True, append_images=images[1:], duration=hold, loop=0, optimize=True)
print(f"wrote {args.out} ({len(images)} frames)")
