"""Make the README animation: run A and run B side by side, walked along the alignment.

    python examples/make_demo_gif.py "data/bb/b1#7" "data/bb/b2#5" --cam top --fp residual --out docs/demo.gif
"""
import argparse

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
ap.add_argument("--out", default="docs/demo.gif")
args = ap.parse_args()

fa, fb = load_run(args.a, args.fps, args.cam), load_run(args.b, args.fps, args.cam)
res = compare(fa, fb, fps=args.fps, fp=args.fp)
shown, verdict = summary(res)
(sa, _), (sb, _) = res["trim_a"], res["trim_b"]
path, W = res["path"], 320
bars = [(_steps(it, path, sa), COLORS[it["kind"]]) for it in shown]
hexbgr = lambda h: tuple(int(h[k:k + 2], 16) for k in (5, 3, 1))

images = []
for s in np.linspace(0, len(path) - 1, args.frames).astype(int):
    i, j = path[s]
    tiles = []
    for f, k, off, name in ((fa, i, sa, "A"), (fb, j, sb, "B")):
        im = cv2.cvtColor(f[k + off], cv2.COLOR_RGB2BGR)
        im = cv2.resize(im, (W, round(im.shape[0] * W / im.shape[1])))
        cv2.putText(im, f"{name} {(k + off) / args.fps:.1f} s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(im)
    top = np.hstack([tiles[0], np.full((tiles[0].shape[0], 6, 3), 255, np.uint8), tiles[1]])
    bar = np.full((44, top.shape[1], 3), 245, np.uint8)
    for (s0, s1), color in bars:
        x0, x1 = (int(top.shape[1] * v / (len(path) - 1)) for v in (s0, s1))
        cv2.rectangle(bar, (x0, 6), (max(x1, x0 + 3), 18), hexbgr(color), -1)
    x = int(top.shape[1] * s / (len(path) - 1))
    cv2.line(bar, (x, 2), (x, 22), (0, 0, 0), 2)
    text = f"{verdict}: {shown[0]['kind']} {shown[0]['text']}" if shown else verdict
    cv2.putText(bar, text[:78], (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1)
    images.append(Image.fromarray(cv2.cvtColor(np.vstack([top, bar]), cv2.COLOR_BGR2RGB)))
images[0].save(args.out, save_all=True, append_images=images[1:], duration=120, loop=0, optimize=True)
print(f"wrote {args.out} ({len(images)} frames)")
