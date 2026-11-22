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
# and a flat strip of red tape (as large, 2.4x wider than high) 0.21-0.33.
DETECT_MIN = 0.15     # detector boxes kept (picking happens later, so thresholds can change without re-detecting)
MIN_SCORE = 0.25
SIZE_RANGE = 4.0      # area within 4x of the object's
ASPECT_RANGE = 1.6    # width/height within 1.6x of the object's
SETTLED = 1.0         # object sizes: within this of its final place, the object has arrived there


@functools.lru_cache(maxsize=1)
def _detector():
    import os
    import torch
    os.environ.setdefault("USE_TF", "0")               # PyTorch only; don't import an installed TensorFlow
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    name = "IDEA-Research/grounding-dino-tiny"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoProcessor.from_pretrained(name), AutoModelForZeroShotObjectDetection.from_pretrained(name).to(dev).eval()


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


class Track:
    """Boxes of one object in one run, detected on demand (every `every`-th frame first, more where needed)."""

    def __init__(self, frames, query, every=5, tail=5):
        self.frames, self.query = frames, query
        self.cands = [np.zeros((0, 5))] * len(frames)
        self.done = np.zeros(len(frames), bool)
        self.box = np.full((len(frames), 5), np.nan)            # the picked box per frame, see pick()
        self.shape = None                                       # (area, width/height) of the object, see pick()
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
        area, aspect = self.shape
        self.box[:] = np.nan
        for k, c in enumerate(self.cands):
            w, h = c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]
            ok = (c[:, 4] >= MIN_SCORE) & (np.abs(np.log(w * h / area)) < np.log(SIZE_RANGE)) & \
                 (np.abs(np.log(w / h / aspect)) < np.log(ASPECT_RANGE))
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


def object_items(fa, fb, query, fps=10, tol=3.0, log=print, ta=None, target=None):
    """Compare where `query` ends in A and in B. Returns (items, track A, track B, object size in pixels).

    Items (kind OBJECT, they fail the run):
      - without a target: the object ends more than `tol` object sizes away from where it ends in A;
        with a target (e.g. "basket"), when it ends inside the target in A: it ends outside the target in B
        (works when the target is somewhere else in B's picture). Both with the moment it got there,
        refined to single frames;
      - it is visible at the end of A but not at the end of B (with the moment it was last seen).
    The object's size and shape are learned from A's first second, so it must be visible there (at its start)."""
    ta, tb = ta or Track(fa, query), Track(fb, query)      # ta: A's track, to reuse it for many B
    start = [c[np.argmax(c[:, 4])] for c in ta.cands[:fps] if len(c) and c[:, 4].max() >= MIN_SCORE]
    if not start:                                       # A's first second: the best box is the object,
        log(f"object check: '{query}' not found at the start of A, skipped")    # waiting alone at its start
        return [], ta, tb, None
    start = np.array(start)
    w, h = start[:, 2] - start[:, 0], start[:, 3] - start[:, 1]
    ta.shape = tb.shape = float(np.median(w * h)), float(np.median(w / h))
    size = ta.shape[0] ** 0.5
    last = lambda c: c[-fps:][np.isfinite(c[-fps:, 0])]
    end_a = last(ta.centres())
    if not len(end_a):
        log(f"object check: '{query}' not visible at the end of A, skipped")
        return [], ta, tb, size
    end_a = np.median(end_a, 0)
    cb = tb.centres()
    end_b = last(cb)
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
    if box_b is not None:                               # A puts it into the target: B must too
        if _inside(end_b, box_b):
            return [], ta, tb, size
        what = f"{query} ends outside the {target} (in A it ends inside)"
    else:
        if target:
            log(f"object check: '{target}' not found, or '{query}' not inside it in A; comparing places instead")
        if d <= tol:
            return [], ta, tb, size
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
