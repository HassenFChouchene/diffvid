"""Export LeRobot episodes as plain mp4 files (one file per run), to use rollout-diff like on any video.

    python experiments/export_mp4.py data/spin/so101-spinning-table-success-head-wrist head ok data/spin/mp4
    python experiments/export_mp4.py data/spin/so101-spinning-table-failures head fail data/spin/mp4
"""
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

from rollout_diff.core import episode_frames

root, cam, tag, out = sys.argv[1:5]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
fps = json.load(open(Path(root) / "meta/info.json"))["fps"]
n = len(pd.read_parquet(Path(root) / "meta/episodes/chunk-000/file-000.parquet"))
for e in range(n):
    f = episode_frames(e, fps, size=None, root=root, cam=cam, width=640)
    w = cv2.VideoWriter(str(out / f"{tag}_{e:02d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (f.shape[2], f.shape[1]))
    for x in f:
        w.write(cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
    w.release()
print(f"wrote {n} files to {out}")
