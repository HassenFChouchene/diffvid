"""Object check: find a named object in every frame and compare where it ends in run A and run B.

The fingerprints follow the arm; a failure where the arm moves normally but the object ends up somewhere
else (knocked off the table) is invisible to them. Here an open-vocabulary detector (Grounding DINO tiny,
Apache-2.0) finds the object by name, and its final place in B is compared with A's.

Measured on the spinning-table runs (README): good runs end at most 0.15 picture widths apart (about 2 cube
sizes); the knocked-off cube ends 0.29 away from the nearest good end.
"""
import functools

import numpy as np

# Which box is the object: score, and size and shape like the object at the start of A. Measured on the
# spinning table: the cube in the basket scores 0.27-0.39 for "cube"; the basket (15x larger) often scores more,
# and a flat strip of red tape (about as large) 0.21-0.33. Stretch = long side / short side of a box: the cube's
# boxes 1.0-1.75 (seen at an angle on the turntable it looks taller, in the basket from above square), the tape's
# 2.25-3.0, over all 28 runs.
DETECT_MIN = 0.15     # detector boxes kept (picking happens later, so thresholds can change without re-detecting)
MIN_SCORE = 0.25
SIZE_RANGE = 4.0      # area within 4x of the object's
STRETCH = 1.5         # a box may be at most 1.5x more stretched than the object at A's start (counted from 1.2)
SETTLED = 1.0         # object sizes: within this of its final place, the object has arrived there
COLOR_DIFF = 25.0     # CIE Lab chroma distance (Delta ab) above which B's object is a different color from A's


@functools.lru_cache(maxsize=1)
def _detector():
    import os
    os.environ.setdefault("USE_TF", "0")               # PyTorch only; don't import an installed TensorFlow
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from .world.models import quiet_model_load, select_device
    name = "IDEA-Research/grounding-dino-tiny"
    dev = select_device()
    with quiet_model_load():
        proc = AutoProcessor.from_pretrained(name)
        mod = AutoModelForZeroShotObjectDetection.from_pretrained(name)
    return proc, mod.to(dev).eval()


def detect(frames, idx, query, min_score=DETECT_MIN):
    """All boxes (k, 5: x0, y0, x1, y1, score) scoring above min_score for `query`, one array per frame of idx.
    All, not only the best: for "cube" the basket often scores higher than the cube inside it.
    ponytail: one frame per call; batches of 8 large images overflowed an 8 GB laptop GPU."""
    import torch
    proc, model = _detector()
    text = query.strip().lower().rstrip(".") + "."
    h, w = frames.shape[1:3]
    out = []
    for k in idx:
        inp = proc(images=[frames[k]], text=[text], return_tensors="pt",
                   size={"shortest_edge": 480, "longest_edge": 1333}).to(model.device)
        with torch.no_grad():
            r = proc.post_process_grounded_object_detection(model(**inp), inp.input_ids, threshold=min_score,
                                                            text_threshold=min_score, target_sizes=[(h, w)])[0]
        out.append(np.c_[r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()].reshape(-1, 5))
    return out


def _stretch(w, h):
    w = np.maximum(w, 1e-3)
    h = np.maximum(h, 1e-3)
    return np.maximum(w / h, h / w)


def _crop_ab(frames, track, fps):
    """Median CIE Lab (a*, b*) chroma of the inner 60% of the object's final box (ignores brightness/shadows).
    Returns None on blank/synthetic all-zero frames or if no valid box exists in the last second."""
    import cv2
    if frames.max() == 0:
        return None
    tail_idx = [k for k in range(max(0, len(frames) - fps), len(frames)) if np.isfinite(track.box[k, 0])]
    if not tail_idx:
        return None
    k = tail_idx[-1]
    x0, y0, x1, y1 = track.box[k, :4]
    h_img, w_img = frames.shape[1:3]
    mx, my = 0.2 * (x1 - x0), 0.2 * (y1 - y0)
    ix0, ix1 = max(0, int(round(x0 + mx))), min(w_img, int(round(x1 - mx)))
    iy0, iy1 = max(0, int(round(y0 + my))), min(h_img, int(round(y1 - my)))
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    crop = frames[k, iy0:iy1, ix0:ix1]
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    return np.median(lab[..., 1:].reshape(-1, 2), axis=0)


class Track:
    """Boxes of one object in one run, detected on demand (every `every`-th frame first, more where needed)."""

    def __init__(self, frames, query, every=5, tail=5):
        self.frames, self.query = frames, query
        self.cands = [np.zeros((0, 5))] * len(frames)
        self.done = np.zeros(len(frames), bool)
        self.box = np.full((len(frames), 5), np.nan)            # the picked box per frame, see pick()
        self.shape = None                                       # (area, stretch) of the object, see pick()
        n = len(frames)
        self.fill(sorted(set(range(0, n, every)) | set(range(max(0, n - tail), n))))

    def fill(self, idx):
        idx = [k for k in idx if not self.done[k]]
        if idx:
            for k, c in zip(idx, detect(self.frames, idx, self.query)):
                self.cands[k] = c
            self.done[idx] = True

    def pick(self):
        """Per frame the best-scoring box that looks like the object (score, size, shape); NaN where none.
        ponytail: fixed size and shape; an object that turns a lot or comes close to the camera needs more."""
        area, stretch = self.shape
        self.box[:] = np.nan
        for k, c in enumerate(self.cands):
            w, h = np.maximum(c[:, 2] - c[:, 0], 1e-3), np.maximum(c[:, 3] - c[:, 1], 1e-3)
            ok = (c[:, 4] >= MIN_SCORE) & (np.abs(np.log(w * h / area)) < np.log(SIZE_RANGE)) & \
                 (_stretch(w, h) <= max(stretch, 1.2) * STRETCH)
            if ok.any():
                self.box[k] = c[ok][np.argmax(c[ok, 4])]
        return self.box

    def centres(self):
        """(N, 2) centres in pixels of the picked boxes; NaN where the object was not found."""
        b = self.pick()
        return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]


def target_box(frames, target):
    """Best box (x0, y0, x1, y1) of the target (e.g. "basket") in the last frame, or None.
    No MIN_SCORE: the basket scored only 0.21-0.27 for "basket" but was always the best box."""
    c = detect(frames, [len(frames) - 1], target)[0]
    return c[np.argmax(c[:, 4]), :4] if len(c) else None


def _inside(p, box):
    return box is not None and box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def _iou(boxes, b):
    """Overlap (intersection over union) of every box in `boxes` (k, >=4) with box b."""
    w = np.clip(np.minimum(boxes[:, 2], b[2]) - np.maximum(boxes[:, 0], b[0]), 0, None)
    h = np.clip(np.minimum(boxes[:, 3], b[3]) - np.maximum(boxes[:, 1], b[1]), 0, None)
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return w * h / (area(boxes) + area(b) - w * h)


def _moved_boxes(track, fps):
    """Per checked frame of A's first 2 s, the best box that is NOT still in the same place at A's end.
    The object is what the robot moves; for "cube", the basket and the turntable often score higher than
    the cube at the start (spinning table: in 4 of 25 runs), but they stay where they are."""
    end = [c for c in track.cands[-fps:] if len(c)]
    end = np.concatenate(end) if end else np.zeros((0, 5))
    out = []
    for c in track.cands[:2 * fps]:
        c = c[c[:, 4] >= MIN_SCORE]
        moved = [b for b in c if not len(end) or _iou(end, b).max() < 0.5]
        if moved:
            out.append(max(moved, key=lambda b: b[4]))
    return np.array(out)


def object_items(fa, fb, query, fps=10, tol=3.0, log=print, ta=None, target=None):
    """Compare where `query` ends in A and in B. Returns (items, track A, track B, object size in pixels).

    Items (kind OBJECT, they fail the run):
      - without a target: the object ends more than `tol` object sizes away from where it ends in A;
        with a target (e.g. "basket"), when it ends inside the target in A: it ends outside the target in B
        (works when the target is somewhere else in B's picture). Both with the moment it got there,
        refined to single frames;
      - it is visible at the end of A but not at the end of B (with the moment it was last seen).
    When the check passes, one item of kind OBJECT OK says so (the outcome is confirmed; see report.summary).
    The object's size and shape are learned from A's first 2 s (boxes that are no longer there at A's end),
    so it must be visible there and the robot must move it in A."""
    ta, tb = ta or Track(fa, query), Track(fb, query)      # ta: A's track, to reuse it for many B
    start = _moved_boxes(ta, fps)
    if not len(start):
        log(f"object check: no '{query}' found at the start of A that A moves, skipped")
        return [], ta, tb, None
    w, h = start[:, 2] - start[:, 0], start[:, 3] - start[:, 1]
    ta.shape = tb.shape = float(np.median(w * h)), float(np.median(_stretch(w, h)))
    size = ta.shape[0] ** 0.5
    last = lambda c: c[-fps:][np.isfinite(c[-fps:, 0])]
    end_a = last(ta.centres())
    cb = tb.centres()
    end_b = last(cb)
    if not len(end_a):
        if len(end_b):
            msg = f"{query} is not visible at the end of A (bad reference), but is present at the end of B"
        else:
            msg = f"{query} is not visible at the end of A or B (cannot confirm outcome)"
        return [dict(kind="OBJECT", b_frame=len(fb) - 1, text=msg)], ta, tb, size
    end_a = np.median(end_a, 0)
    if not len(end_b):                                  # gone: find the last frame where B still shows it
        seen = np.flatnonzero(np.isfinite(cb[:, 0]))
        if not len(seen):
            return [dict(kind="OBJECT", b_frame=0, text=f"no '{query}' found anywhere in B")], ta, tb, size
        k = seen[-1]
        tb.fill(range(k + 1, min(k + 6, len(fb))))      # pin it down to one frame
        k = np.flatnonzero(np.isfinite(tb.centres()[:, 0]))[-1]
        return [dict(kind="OBJECT", b_frame=int(k), text=f"{query} is not seen at the end of B (it is in A); "
                     f"last seen at B {k / fps:.1f} s")], ta, tb, size
    end_b = np.median(end_b, 0)
    d = np.linalg.norm(end_b - end_a) / size
    box_a = target_box(fa, target) if target else None
    box_b = target_box(fb, target) if _inside(end_a, box_a) else None
    ab_a, ab_b = _crop_ab(fa, ta, fps), _crop_ab(fb, tb, fps)
    color_diff = float(np.linalg.norm(ab_a - ab_b)) if (ab_a is not None and ab_b is not None) else 0.0
    place_ok = (_inside(end_b, box_b) if box_b is not None else d <= tol)
    if place_ok:
        where_txt = f"inside the {target}, like in A" if box_b is not None else f"{d:.1f} object sizes from where it ends in A"
        if color_diff > COLOR_DIFF:
            return [dict(kind="OBJECT", b_frame=len(fb) - 1, color_diff=color_diff,
                         text=f"{query} ends {where_txt}, but its color differs from A (Lab Δab={color_diff:.0f})")], ta, tb, size
        return [dict(kind="OBJECT OK", b_frame=len(fb) - 1, text=f"{query} ends {where_txt}")], ta, tb, size
    if box_b is not None:                               # A puts it into the target: B must too
        what = f"{query} ends outside the {target} (in A it ends inside)"
    else:
        if target:
            log(f"object check: '{target}' not found, or '{query}' not inside it in A; comparing places instead")
        what = f"{query} ends {d:.1f} object sizes away from where it ends in A"
    for _ in range(2):                                  # when did it get to its final place? (refine once)
        cb = tb.centres()
        far = np.flatnonzero(np.linalg.norm(cb - end_b, axis=1) / size > SETTLED)
        k0 = far[-1] if len(far) else 0                 # last frame it was seen somewhere else
        near = np.flatnonzero(np.isfinite(cb[:, 0]) & (np.arange(len(cb)) > k0))
        k1 = near[0] if len(near) else len(cb) - 1      # first frame it is seen at its final place
        tb.fill(range(k0 + 1, k1))
    tb.pick()                                       # boxes for draw(), including the refined frames
    when = f"it arrives there at B {k1 / fps:.1f} s" + (f" (not seen, or elsewhere, since B {k0 / fps:.1f} s)"
                                                       if len(far) and k1 - k0 > 1 else "")
    return [dict(kind="OBJECT", b_frame=int(k1), dist=float(d),
                 text=f"{what}; {when}")], ta, tb, size


def draw(frames, track, color=(20, 184, 166)):
    """Copy of the frames with the object's box drawn (nearest detection within 2 frames)."""
    import cv2
    out = frames.copy()
    found = np.flatnonzero(np.isfinite(track.box[:, 0]))
    if not len(found):
        return out
    for k in range(len(out)):
        n = found[np.argmin(np.abs(found - k))]
        if abs(n - k) <= 2:
            x0, y0, x1, y1 = track.box[n, :4].astype(int)
            cv2.rectangle(out[k], (x0, y0), (x1, y1), color, 2)
    return out
