"""Object log: what happened to every object the robot moved, followed with SAM 2.1 or SAM 3.

run_log(frames, s, arm_end, fps=10, tracker="sam2")   one record per object of one run:
    forward  - things whose own start pixels changed by the end are cut out on the robot-free start picture
               (SAM 2.1 point prompts or SAM 3 concept/box-grounded masks) and followed forward: when each
               moved, where it ended (box, oriented shape, end DINO look), or when it was lost from view,
               and whether the arm still holds it at the end.
    backward - new things in the end picture (changed cells + small pixel spots), not the robot, are cut out
               and followed back in time: when each arrived.
teach_objects(logs, zones=None)   match objects across good runs by look; per object learn whether it moves,
               which taught ROI (zone) it normally lands in, where it ends (relative to another object,
               start-frame anchor, ROI, or tabletop spots), its oriented end shape & end look, and where
               new things normally appear.
check_objects(taught, log, zones=None, zone_failed=None)
               Failures (red):   NOT MOVED, NOT PLACED, DROPPED, STILL HELD, WRONG POSE, EXTRA.
               Differences (amber): SLIGHT SHIFT, POSE DIFF (minor shift/tilt that is not a task failure).
"""
import contextlib
import gc
import cv2
import numpy as np

from . import report as R
from . import teach as T

KINDS = {"NOT MOVED": "#b91c1c", "NOT PLACED": "#ea580c", "DROPPED": "#be123c", "STILL HELD": "#9333ea",
         "WRONG POSE": "#0e7490", "EXTRA": "#ca8a04"}
DIFF_KINDS = {"SLIGHT SHIFT": "#d97706", "POSE DIFF": "#0284c7"}
R.COLORS.update(KINDS)
R.COLORS.update(DIFF_KINDS)
R.FAILS.update(KINDS)

MAX_OBJ = 8              # objects followed per direction (keeps GPU memory bounded)
STEP = 2                 # base stride (5 fps at 10 fps)
MAX_TRACK_FRAMES = 80    # adaptive cap on followed frames per video pass (prevents OOM on long clips)
SOLID = 0.22             # a mask counts as "seen" at >= 22 % of its first area
NEW_SHARE = 0.5          # a thing is new / gone when half its own pixels differ between start and end
ARRIVE_MIN = 1.0         # something "arriving" in the first second was there from the start
MATCH_MIN = 0.5          # cosine of two object looks to count as the same object across runs
MARGIN = 1.5             # leave-one-out bars are the worst good run times this
SHAPE_TOL = 1.4          # legacy axis-aligned h/w tolerance (used for mild / extreme flip checks)
ELONG_FAIL_TOL = 1.8     # rotation-invariant elongation factor required for WRONG POSE failure
ELONG_DIFF_TOL = 1.5     # milder elongation factor -> amber POSE DIFF (difference, not failure)
PLACE_FLOOR = 0.055      # minimum tabletop placement bar when rel is None (prevents razor-thin bars)
SHIFT_MULT = 1.8         # small overshoot up to this multiple of bar -> amber SLIGHT SHIFT
SAM3_SCORE = 0.32        # minimum SAM 3 confidence score for concept-detected objects
EXTRA_SCORE = 0.45       # minimum mask confidence to emit an EXTRA / NOT MOVED failure
DROP_SCORE = 0.60        # minimum mask confidence to emit an external DROPPED when target ROI failed
DROP_MAX_JUMP = 0.25     # maximum single-step centroid jump for a smooth physical fall/drop track
HELD_COVER = 0.55        # minimum end-arm mask coverage for STILL HELD
ID_SWITCH_JUMP = 0.60    # single-step centroid jump threshold for SAM ID-switch guard
EDGE_SLIVER_MAX = 0.06   # max perpendicular depth of thin frame-border artifacts
END_LOOK_CAP = 0.85      # upper cap on anchor end_look cosine bar (avoids razor-thin 0.91 bars)
SAM3_PROMPTS = ("object", "utensil or tool or screw or part")


# ---------------------------------------------------------------- geometry & ROI helpers
def _box(m):
    ys, xs = np.nonzero(m)
    h, w = m.shape
    return [float(xs.min() / w), float(ys.min() / h), float((xs.max() + 1) / w), float((ys.max() + 1) / h)]


ctr = lambda b: (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))
size = lambda b: max(b[2] - b[0], b[3] - b[1])
dist = lambda p, q: float(np.hypot(p[0] - q[0], p[1] - q[1]))


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / max(u, 1e-9)


def _touches(a, b, pad=0.015):
    return (min(a[2], b[2]) - max(a[0], b[0]) >= -pad) and (min(a[3], b[3]) - max(a[1], b[1]) >= -pad)


def _edge_sliver(box, max_depth=EDGE_SLIVER_MAX):
    """True for thin masks wedged against the camera border (cable/arm-base/edge flicker, not a real object)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return ((y0 <= 0.005 and h <= max_depth) or (y1 >= 0.995 and h <= max_depth)
            or (x0 <= 0.005 and w <= max_depth) or (x1 >= 0.995 and w <= max_depth))


def _max_jump(path):
    """Largest single-step centroid jump along a tracked path."""
    if not path or len(path) < 2:
        return 0.0
    return max((dist(a, b) for a, b in zip(path[:-1], path[1:]) if a and b), default=0.0)


def _is_id_switch(o, fwd_objs):
    """True when a tracker jumped across most of the frame in one step and latched onto another tracked object."""
    j = _max_jump(o.get("path"))
    if j < ID_SWITCH_JUMP:
        return False
    for q in fwd_objs:
        if q is o or q.get("lost"):
            continue
        if _iou(o["end"], q["end"]) >= 0.65:
            qj = _max_jump(q.get("path"))
            if qj + 0.15 < j or float(q.get("score", 0.0)) > float(o.get("score", 0.0)) + 0.05:
                return True
    return False


def _cover(box, mask):
    """Share of the box covered by a (H, W) bool mask."""
    h, w = mask.shape
    x0, y0 = int(box[0] * w), int(box[1] * h)
    crop = mask[y0:max(y0 + 1, int(np.ceil(box[3] * h))), x0:max(x0 + 1, int(np.ceil(box[2] * w)))]
    return float(crop.mean()) if crop.size else 0.0


def _shape(b, h, w):
    return float((b[3] - b[1]) * h / max(1e-6, (b[2] - b[0]) * w))


def _mask_elong(m, fallback_shape=1.0):
    """Rotation-invariant major/minor elongation (>= 1.0) from minAreaRect of a bool mask."""
    if m is not None:
        ys, xs = np.nonzero(m)
        if xs.size >= 5:
            pts = np.stack([xs, ys], axis=1).astype(np.float32)
            (_, (rw, rh), _) = cv2.minAreaRect(pts)
            lo, hi = min(rw, rh), max(rw, rh)
            return float(max(hi, 1.0) / max(lo, 1.0))
    s = max(float(fallback_shape), 1e-4)
    return float(max(s, 1.0 / s))


def _eff_step(n, step=STEP):
    """Adaptive stride capping tracked frames at MAX_TRACK_FRAMES so long clips never OOM."""
    if n <= 1:
        return 1
    if n <= MAX_TRACK_FRAMES:
        return max(1, int(step))
    return max(int(step), int(np.ceil((n - 1) / MAX_TRACK_FRAMES)))


def _in_zone(box_or_pt, zm, dilate=0):
    """Whether a normalized box [x0,y0,x1,y1] or point (x,y) lands inside a (G, G) bool zone mask."""
    zm = np.asarray(zm, dtype=bool)
    if not zm.any():
        return False
    if dilate > 0:
        k = 2 * dilate + 1
        zm = cv2.dilate(zm.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    g = zm.shape[0]
    if len(box_or_pt) == 2:
        c = min(g - 1, max(0, int(box_or_pt[0] * g)))
        r = min(g - 1, max(0, int(box_or_pt[1] * g)))
        return bool(zm[r, c])
    x0, y0, x1, y1 = box_or_pt
    cx, cy = ctr(box_or_pt)
    cr = min(g - 1, max(0, int(cy * g)))
    cc = min(g - 1, max(0, int(cx * g)))
    if zm[cr, cc]:
        return True
    r0, r1 = max(0, int(y0 * g)), min(g, max(int(y0 * g) + 1, int(np.ceil(y1 * g))))
    c0, c1 = max(0, int(x0 * g)), min(g, max(int(x0 * g) + 1, int(np.ceil(x1 * g))))
    sub = zm[r0:r1, c0:c1]
    return bool(sub.size and float(sub.mean()) >= 0.25)


def _zone_of(box_or_pt, zones, dilate=0):
    """Best matching zone index (0-based) for a normalized box or point, or None."""
    if zones is None or len(zones) == 0:
        return None
    best_z, best_ov = None, 0.0
    for z, zm in enumerate(zones):
        zm_b = np.asarray(zm, dtype=bool)
        if dilate > 0:
            k = 2 * dilate + 1
            zm_b = cv2.dilate(zm_b.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        if not _in_zone(box_or_pt, zm_b, dilate=0):
            continue
        if len(box_or_pt) == 2:
            return z
        g = zm_b.shape[0]
        x0, y0, x1, y1 = box_or_pt
        r0, r1 = max(0, int(y0 * g)), min(g, max(int(y0 * g) + 1, int(np.ceil(y1 * g))))
        c0, c1 = max(0, int(x0 * g)), min(g, max(int(x0 * g) + 1, int(np.ceil(x1 * g))))
        ov = float(zm_b[r0:r1, c0:c1].mean()) if (r1 > r0 and c1 > c0) else 1.0
        if ov > best_ov:
            best_z, best_ov = z, ov
    return best_z


def _dedup_scored(cand):
    """NMS over (score, mask) candidates, keeping highest confidence first."""
    keep = []
    for sc, m in sorted(cand, key=lambda x: -x[0]):
        if all((m & k).sum() < 0.5 * min(m.sum(), k.sum()) for _, k in keep):
            keep.append((float(sc), m))
    return keep


# ---------------------------------------------------------------- per run: SAM 2.1 / SAM 3 cut & follow
def _cut_sam2(img, pts, near, min_frac=0.0003, max_frac=0.05):
    """One SAM 2.1 point prompt per point -> de-duplicated (score, mask) single-object masks."""
    import torch
    from .world.models import _sam2
    if not pts:
        return []
    proc, mod = _sam2()
    cand = []
    for i0 in range(0, len(pts), 64):
        chunk = pts[i0:i0 + 64]
        inp = proc(images=img, input_points=[[[p] for p in chunk]], input_labels=[[[1]] * len(chunk)],
                   return_tensors="pt").to(mod.device)
        with torch.no_grad():
            out = mod(**inp, multimask_output=True)
        pm = proc.post_process_masks(out.pred_masks.float().cpu(), inp["original_sizes"])[0] > 0
        ious = out.iou_scores.float().cpu()[0]
        del inp, out
        for p in range(pm.shape[0]):
            for k in np.argsort(-ious[p].numpy()):
                m = pm[p, k].numpy()
                if min_frac <= m.mean() <= max_frac and (m & near).sum() >= 0.6 * m.sum():
                    cand.append((float(ious[p, k]), m))
                    break
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _dedup_scored(cand)


def _cut_sam3(img, pts, near, min_frac=0.0003, max_frac=0.05, score_thr=SAM3_SCORE):
    """Concept-grounded SAM 3 detection + box-exemplar rescue on uncovered changed regions -> (score, mask)."""
    import torch
    from PIL import Image
    from .world.models import _sam3
    h, w = img.shape[:2]
    if not near.any():
        return []
    proc, _, dev = _sam3()
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
    cand = []
    pil_img = Image.fromarray(img)

    def collect(state, min_sc, near_req):
        masks_t = state.get("masks")
        scores_t = state.get("scores")
        if masks_t is None or scores_t is None or len(scores_t) == 0:
            return
        masks_np = masks_t.detach().cpu().numpy()
        scores_np = scores_t.detach().float().cpu().numpy()
        for m, sc in zip(masks_np, scores_np):
            if float(sc) < min_sc:
                continue
            mb = m[0] if m.ndim == 3 else m
            if mb.shape != (h, w):
                mb = cv2.resize(mb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            else:
                mb = mb.astype(bool)
            area = int(mb.sum())
            if area == 0:
                continue
            frac = area / float(h * w)
            if min_frac <= frac <= max_frac and (mb & near).sum() >= near_req * area:
                cand.append((float(sc), mb))

    with torch.inference_mode(), amp:
        proc.set_confidence_threshold(min(score_thr, 0.25))
        state = proc.set_image(pil_img)
        for prompt in SAM3_PROMPTS:
            proc.reset_all_prompts(state)
            st = proc.set_text_prompt(prompt, state)
            collect(st, score_thr, 0.55)
        kept_so_far = _dedup_scored(cand)
        covered = np.zeros((h, w), bool)
        for _, km in kept_so_far:
            covered |= km
        # Rescue small / unusual changed blobs missed by text concepts via SAM 3 geometric box prompts
        nc, lab, stats, _ = cv2.connectedComponentsWithStats(near.astype(np.uint8), 8)
        for cid in range(1, nc):
            comp = lab == cid
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < max(16, int(0.5 * min_frac * h * w)) or area > int(3.0 * max_frac * h * w):
                continue
            if (comp & covered).sum() >= 0.25 * area:
                continue
            x0, y0 = stats[cid, cv2.CC_STAT_LEFT], stats[cid, cv2.CC_STAT_TOP]
            bw, bh = stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT]
            box_cxcywh = [float((x0 + 0.5 * bw) / w), float((y0 + 0.5 * bh) / h),
                          float(max(bw / w, 0.02)), float(max(bh / h, 0.02))]
            proc.reset_all_prompts(state)
            st = proc.add_geometric_prompt(box=box_cxcywh, label=True, state=state)
            collect(st, max(score_thr + 0.05, 0.35), 0.60)
        del state
    return _dedup_scored(cand)


def _cut(img, pts, near, min_frac=0.0003, max_frac=0.05, tracker="sam2"):
    if tracker == "sam3":
        return _cut_sam3(img, pts, near, min_frac=min_frac, max_frac=max_frac)
    return _cut_sam2(img, pts, near, min_frac=min_frac, max_frac=max_frac)


def _follow_sam2(frames, masks, step=STEP):
    """All objects in one SAM 2.1 video pass -> (idx, per-object tracks, last non-empty mask per object)."""
    import torch
    from .world.models import _sam2_video
    n, h, w = frames.shape[:3]
    eff = _eff_step(n, step)
    idx = list(range(0, n, eff)) + ([n - 1] if (n - 1) % eff else [])
    proc, mod, dev, dtype = _sam2_video()
    ids = list(range(len(masks)))
    track = {i: [] for i in ids}
    last_masks = {i: masks[i].astype(bool) for i in ids}
    with torch.inference_mode():
        sess = proc.init_video_session(
            video=frames[idx],
            inference_device=dev,
            processing_device="cpu",
            video_storage_device="cpu",
            inference_state_device=dev,
            dtype=dtype,
        )
        try:
            proc.add_inputs_to_inference_session(sess, frame_idx=0, obj_ids=list(ids), input_masks=[m.astype(np.float32) for m in masks])
            for out in mod.propagate_in_video_iterator(sess, start_frame_idx=0):
                ms = proc.post_process_masks([out.pred_masks], original_sizes=[(h, w)], binarize=True)[0]
                for k, i in enumerate(sess.obj_ids):
                    m = ms[k, 0].cpu().numpy().astype(bool)
                    a = int(m.sum())
                    track[int(i)].append((_box(m) if a else None, a))
                    if a:
                        last_masks[int(i)] = m
        finally:
            try:
                sess.reset_inference_session()
            except Exception:
                pass
            del sess
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return idx, [track[i] for i in ids], [last_masks[i] for i in ids]


def _follow_sam3(frames, masks, step=STEP):
    """All objects in one SAM 3 video pass -> (idx, per-object tracks, last non-empty mask per object)."""
    import torch
    from .world.models import _sam3
    n, h, w = frames.shape[:3]
    eff = _eff_step(n, step)
    idx = list(range(0, n, eff)) + ([n - 1] if (n - 1) % eff else [])
    _, tracker, dev = _sam3()
    img_sz = int(getattr(tracker, "image_size", 1008))
    ids = list(range(len(masks)))
    track = {i: [] for i in ids}
    last_masks = {i: masks[i].astype(bool) for i in ids}

    # Build CPU float16 normalized video tensor matching SAM 3 load_video_frames (mean=0.5, std=0.5)
    images = torch.empty((len(idx), 3, img_sz, img_sz), dtype=torch.float16)
    for t_i, f_i in enumerate(idx):
        rs = cv2.resize(frames[f_i], (img_sz, img_sz), interpolation=cv2.INTER_LINEAR)
        ten = torch.from_numpy(rs).permute(2, 0, 1).to(dtype=torch.float16)
        images[t_i] = (ten / 255.0 - 0.5) / 0.5

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
    st = None
    with torch.inference_mode(), amp:
        try:
            st = tracker.init_state(
                video_height=h,
                video_width=w,
                num_frames=len(idx),
                offload_video_to_cpu=True,
                offload_state_to_cpu=False,
            )
            st["images"] = images
            for i, m in enumerate(masks):
                tracker.add_new_mask(st, frame_idx=0, obj_id=i, mask=torch.as_tensor(m.astype(np.bool_)))
            for _, obj_ids, _, video_res_masks, obj_scores in tracker.propagate_in_video(
                st,
                start_frame_idx=0,
                max_frame_num_to_track=len(idx),
                reverse=False,
                propagate_preflight=True,
                tqdm_disable=True,
            ):
                scores_flat = None
                if obj_scores is not None:
                    scores_flat = obj_scores.detach().float().cpu().reshape(-1).numpy()
                for k, oid in enumerate(obj_ids):
                    present = True if scores_flat is None or k >= len(scores_flat) else float(scores_flat[k]) > -2.0
                    if present:
                        m = (video_res_masks[k, 0] > 0.0).detach().cpu().numpy().astype(bool)
                        a = int(m.sum())
                    else:
                        m, a = None, 0
                    track[int(oid)].append((_box(m) if a else None, a))
                    if a:
                        last_masks[int(oid)] = m
        finally:
            if st is not None:
                try:
                    tracker.clear_all_points_in_video(st)
                except Exception:
                    pass
                del st
            del images
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return idx, [track[i] for i in ids], [last_masks[i] for i in ids]


def _follow(frames, masks, step=STEP, tracker="sam2"):
    if tracker == "sam3":
        return _follow_sam3(frames, masks, step=step)
    return _follow_sam2(frames, masks, step=step)


def _feat(F, m):
    """Mean unit feature (G x G x D) over the grid cells an object's mask covers."""
    g = F.shape[0]
    cells = cv2.resize(m.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA)
    sel = cells >= 0.3 if (cells >= 0.3).any() else cells >= cells.max()
    v = F[sel].mean(0)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def run_log(frames, s, arm_end=None, fps=10, tracker="sam2"):
    """One run -> dict(objects=[...]). `s` is teach.run_state of the same frames."""
    n, h, w = frames.shape[:3]
    changed = T._changed(s)
    g = changed.shape[0]
    lab = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
    differ = np.linalg.norm(lab(s["start_img"]) - lab(s["end_img"]), axis=-1) > 12       # pixel changed start -> end
    cells = [[float((c + 0.5) * w / g), float((r + 0.5) * h / g)] for r, c in zip(*np.nonzero(changed))]
    near = cv2.resize(cv2.dilate(changed.astype(np.uint8), np.ones((3, 3), np.uint8)), (w, h),
                      interpolation=cv2.INTER_NEAREST) > 0
    arm = arm_end if arm_end is not None else np.zeros((h, w), bool)
    objs = []
    # forward: things that left their start spot (ignore low-confidence tracker artifacts)
    fwd_scored = sorted(
        ((sc, m) for sc, m in _cut(s["start_img"], cells, near, tracker=tracker)
         if float(sc) >= EXTRA_SCORE and differ[m].mean() >= NEW_SHARE),
        key=lambda x: -(x[0] * differ[x[1]].mean()),
    )[:MAX_OBJ]
    if fwd_scored:
        fwd_scores, fwd = [sc for sc, _ in fwd_scored], [m for _, m in fwd_scored]
        idx, tracks, last_ms = _follow(frames, fwd, tracker=tracker)
        for sc, m, tr, m_end in zip(fwd_scores, fwd, tracks, last_ms):
            b0 = _box(m)
            a0 = max(1.0, float(np.median([a for _, a in tr[:3]])))
            seen = [k for k, (b, a) in enumerate(tr) if b is not None and a >= max(25, SOLID * a0)]
            moved = [k for k in seen if dist(ctr(tr[k][0]), ctr(b0)) > 0.5 * size(b0)]
            lost = bool(seen) and seen[-1] < len(tr) - 2
            end = tr[seen[-1]][0] if seen else b0
            k0 = max(0, moved[0] - 3) if moved else 0
            sh = _shape(end, h, w)
            acov = _cover(end, arm)
            end_area = float(tr[seen[-1]][1]) if seen else float(a0)
            area_ratio = round(end_area / max(a0, 1.0), 3)
            ef = _feat(s["E"], m_end) if (m_end is not None and m_end.any() and not lost) else _cell(s["E"], ctr(end))
            # Arrival frame: first tracked frame where the object reaches its final spot `end` and stays there
            end_c, end_sz = ctr(end), max(size(end), 0.03)
            away = [k for k in seen if dist(ctr(tr[k][0]), end_c) > 0.5 * end_sz]
            if lost:
                f_arrive = int(idx[seen[-1]]) if seen else None
            elif away:
                after = [k for k in seen if k > away[-1]]
                f_arrive = int(idx[after[0]]) if after else (int(idx[seen[-1]]) if seen else None)
            else:
                f_arrive = int(idx[moved[0]]) if moved else None
            path_pts = [list(ctr(b0))] + [list(ctr(tr[k][0])) for k in seen if k >= k0]
            path_f = [int(idx[k0])] + [int(idx[k]) for k in seen if k >= k0]
            objs.append(dict(src="fwd", feat=_feat(s["S"], m), end_feat=ef, colour=T.colour(s["start_img"], b0), b0=b0,
                             moved=bool(moved), f_move=idx[moved[0]] if moved else None, f_arrive=f_arrive,
                             end=end, lost=lost, f_lost=idx[seen[-1]] if lost else None,
                             held=(not lost) and acov >= HELD_COVER,
                             arm_cover=round(acov, 3), area_ratio=area_ratio, shape=sh,
                             elong=_mask_elong(m_end if not lost else None, sh),
                             score=round(float(sc), 3), track_len=len(seen),
                             path=path_pts, path_f=path_f))
    # backward: new things at the end that are not a forward object's end and not the robot
    k, _, st, cen = cv2.connectedComponentsWithStats(cv2.morphologyEx(differ.astype(np.uint8), cv2.MORPH_OPEN,
                                                                      np.ones((2, 2), np.uint8)), 8)
    pts = cells + [[float(cen[i][0]), float(cen[i][1])] for i in range(1, k) if 8 <= st[i, 4] <= 0.01 * h * w]
    near_e = near | (cv2.dilate(differ.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    ends = [o["end"] for o in objs if o["moved"] and not o["lost"]]
    k_arm = max(3, int(0.05 * max(h, w))) | 1                     # next to the arm at the end: cannot tell what it is
    arm_near = cv2.dilate(arm.astype(np.uint8), np.ones((k_arm, k_arm), np.uint8)) > 0
    back_scored = [
        (sc, m) for sc, m in _cut(s["end_img"], pts, near_e, tracker=tracker)
        if differ[m].mean() >= NEW_SHARE and not (m & arm_near).any()
        and not _edge_sliver(_box(m))
        and not any(_iou(_box(m), e) >= 0.3 for e in ends)
    ]
    back_scored = sorted(
        back_scored,
        key=lambda x: -(x[0] * differ[x[1]].mean() if tracker == "sam3" else differ[x[1]].mean()),
    )[:MAX_OBJ]
    if back_scored:
        back_scores, back = [sc for sc, _ in back_scored], [m for _, m in back_scored]
        idx_r, tracks_r, _ = _follow(np.ascontiguousarray(frames[::-1]), back, tracker=tracker)
        eff = _eff_step(n, STEP)
        tail_steps = max(10, int(round(30 * STEP / max(eff, 1))))
        for sc, m, tr in zip(back_scores, back, tracks_r):
            bE = _box(m)
            a0 = max(1.0, float(np.median([a for _, a in tr[:3]])))
            ok = lambda b, a: b is not None and a >= max(25, SOLID * a0)
            j = next((j for j, (b, a) in enumerate(tr) if not (ok(b, a) and dist(ctr(b), ctr(bE)) <= 0.5 * size(bE))), len(tr))
            f_arrive = n - 1 - idx_r[j - 1] if j > 0 else n - 1
            if f_arrive / fps <= ARRIVE_MIN or (n - 1 - f_arrive) / fps < ARRIVE_MIN:
                continue          # first second: there from the start; last second: not told apart from the robot
            before_idx = [i for i in range(j, min(len(tr), j + tail_steps)) if ok(*tr[i])]
            before = [list(ctr(tr[i][0])) for i in before_idx]
            before_f = [int(n - 1 - idx_r[i]) for i in before_idx]
            sh = _shape(bE, h, w)
            objs.append(dict(src="back", feat=_feat(s["E"], m), end_feat=_feat(s["E"], m),
                             colour=T.colour(s["end_img"], bE), b0=None, moved=True,
                             f_move=f_arrive, f_arrive=f_arrive, end=bE, lost=False, f_lost=None, held=False, arm_cover=0.0,
                             shape=sh, elong=_mask_elong(m, sh), score=round(float(sc), 3),
                             track_len=j + len(before), path=before[::-1] + [list(ctr(bE))],
                             path_f=before_f[::-1] + [int(f_arrive)]))
    return dict(objects=objs, n=n, fps=fps, hw=[h, w], S=s["S"], valid=s["valid_s"], E=s["E"], tracker=tracker)


def summary(log):
    """JSON-able digest of a run's log (for the scorer and for debugging)."""
    r = lambda b: None if b is None else [round(float(v), 3) for v in b]
    return [dict(src=o["src"], colour=o["colour"], b0=r(o["b0"]), end=r(o["end"]), moved=bool(o["moved"]),
                 lost=bool(o["lost"]), held=bool(o["held"]), shape=round(float(o["shape"]), 2),
                 elong=round(float(o.get("elong", max(o["shape"], 1.0 / max(o["shape"], 1e-4)))), 2),
                 score=round(float(o.get("score", 1.0)), 2),
                 f_move=o["f_move"], f_lost=o["f_lost"]) for o in log["objects"]]


def _cell(S, p):
    """Unit feature around a point (3x3 cells) of a G x G x D start picture."""
    g = S.shape[0]
    r, c = min(g - 1, max(0, int(p[1] * g))), min(g - 1, max(0, int(p[0] * g)))
    v = S[max(0, r - 1):r + 2, max(0, c - 1):c + 2].reshape(-1, S.shape[-1]).mean(0)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def _locate(S, A, valid=None):
    """Where the thing that looks like A stands in a start picture: centre of the best-matching patch of cells."""
    m = (S @ np.asarray(A, np.float32)).astype(np.float32)
    if valid is not None:
        m = np.where(valid, m, -1.0)
    g = m.shape[0]
    r, c = np.unravel_index(int(np.argmax(m)), m.shape)
    _, lab = cv2.connectedComponents((m >= m.max() - 0.1).astype(np.uint8), connectivity=8)
    ys, xs = np.nonzero(lab == lab[r, c])
    return (float((xs.mean() + 0.5) / g), float((ys.mean() + 0.5) / g))


# ---------------------------------------------------------------- teach
def _loo(points):
    """Leave-one-out spread: the worst distance from a run's point to the nearest point of the other runs."""
    worst = 0.0
    for i, p in enumerate(points):
        others = [q for j, q in enumerate(points) if j != i]
        if others:
            worst = max(worst, min(dist(p, q) for q in others))
    return worst


def _scatter(points):
    """Global spatial spread (max distance from median point): stays meaningful even when N is large."""
    if len(points) < 2:
        return 0.0
    med = np.median(np.asarray(points, np.float64), axis=0)
    return max(dist(p, med) for p in points)


def _match_score(o, p):
    """Start appearance cosine with a mild end-appearance tie-breaker for objects packed together at t=0."""
    s_sim = float(np.asarray(o["feat"], np.float32) @ np.asarray(p["feat"], np.float32))
    if not o.get("lost") and o.get("end_feat") is not None and p.get("end_feat") is not None:
        e_sim = float(np.asarray(o["end_feat"], np.float32) @ np.asarray(p["end_feat"], np.float32))
        return s_sim, 0.80 * s_sim + 0.20 * e_sim
    return s_sim, s_sim


def teach_objects(logs, zones=None):
    """Good-run logs (+ optional taught ROI zones) -> JSON-able taught objects."""
    from scipy.optimize import linear_sum_assignment
    n_runs = len(logs)
    has_zones = zones is not None and len(zones) > 0
    protos = []                                                    # dict(feat, end_feat, members={run: obj})
    for r, L in enumerate(logs):
        objs = [o for o in L["objects"] if o["src"] == "fwd" and float(o.get("score", 1.0)) >= EXTRA_SCORE]
        if protos and objs:
            s_sim = np.zeros((len(objs), len(protos)), np.float32)
            c_sim = np.zeros((len(objs), len(protos)), np.float32)
            for i, o in enumerate(objs):
                for j, p in enumerate(protos):
                    s_sim[i, j], c_sim[i, j] = _match_score(o, p)
            rows, cols = linear_sum_assignment(-c_sim)
            used = set()
            for i, j in zip(rows, cols):
                if s_sim[i, j] >= MATCH_MIN:
                    protos[j]["members"][r] = objs[i]
                    used.add(i)
            objs = [o for i, o in enumerate(objs) if i not in used]
        protos += [dict(members={r: o}) for o in objs]
        for p in protos:
            v = np.mean([o["feat"] for o in p["members"].values()], 0)
            p["feat"] = v / max(float(np.linalg.norm(v)), 1e-8)
            efs = [np.asarray(o["end_feat"], np.float32) for o in p["members"].values()
                   if not o.get("lost") and o.get("end_feat") is not None]
            if efs:
                ve = np.mean(efs, 0)
                p["end_feat"] = ve / max(float(np.linalg.norm(ve)), 1e-8)
            else:
                p["end_feat"] = None
    protos = [p for p in protos if len(p["members"]) >= max(2, (n_runs + 1) // 2)]
    out = []
    for pi, p in enumerate(protos):
        mem = p["members"]
        feats = [np.asarray(o["feat"], np.float32) for o in mem.values()]
        look = [float(f @ (np.sum(feats, 0) - f) / max(1e-8, np.linalg.norm(np.sum(feats, 0) - f))) for f in feats] \
            if len(feats) > 1 else [1.0]
        ends = {r: ctr(o["end"]) for r, o in mem.items() if o["moved"] or not o["lost"]}
        end_boxes = {r: o["end"] for r, o in mem.items() if o["moved"] or not o["lost"]}
        sz = float(np.median([size(o["end"]) for o in mem.values()]))
        # Learn target ROI (zone_id) if most good runs place this object inside the same zone
        zone_id = None
        if has_zones and end_boxes:
            z_votes = [_zone_of(b, zones, dilate=0) for b in end_boxes.values()]
            valid_z = [z for z in z_votes if z is not None]
            if valid_z:
                top_z = max(set(valid_z), key=valid_z.count)
                if valid_z.count(top_z) >= max(2, int(np.ceil(0.6 * len(end_boxes)))):
                    zone_id = int(top_z)
            if zone_id is None:
                z_near = [_zone_of(b, zones, dilate=1) for b in end_boxes.values()]
                valid_zn = [z for z in z_near if z is not None]
                if valid_zn:
                    top_z = max(set(valid_zn), key=valid_zn.count)
                    if valid_zn.count(top_z) >= max(2, int(np.ceil(0.75 * len(end_boxes)))):
                        zone_id = int(top_z)
        elongs = [float(o.get("elong", max(o["shape"], 1.0 / max(o["shape"], 1e-4)))) for o in mem.values()]
        end_feats = [np.asarray(o["end_feat"], np.float32) for o in mem.values() if o.get("end_feat") is not None]
        end_feat, end_feat_bar = None, -1.0
        if len(end_feats) >= 2:
            tot = np.sum(end_feats, 0)
            ef_loo = [float(f @ ((tot - f) / max(1e-8, np.linalg.norm(tot - f)))) for f in end_feats]
            ef_mean = tot / max(1e-8, float(np.linalg.norm(tot)))
            end_feat = ef_mean.tolist()
            end_feat_bar = round(float(np.clip(min(ef_loo) - 0.08, 0.35, 0.65)), 3)
        bar = round(max(MARGIN * _loo(list(ends.values())), 0.75 * sz, PLACE_FLOOR), 3)
        fail_bar = round(max(SHIFT_MULT * bar, bar + 0.06), 3)
        out.append(dict(id=pi, feat=p["feat"].tolist(), colour=next(iter(mem.values()))["colour"],
                        start=[round(v, 3) for v in np.median([ctr(o["b0"]) for o in mem.values()], 0)],
                        n=len(mem), moved=float(np.mean([o["moved"] for o in mem.values()])),
                        held_ok=any(o["held"] for o in mem.values()), look_bar=round(min(look) - 0.05, 3),
                        ends={str(r): list(e) for r, e in ends.items()}, size=round(sz, 3),
                        shape=[round(min(o["shape"] for o in mem.values()), 3),
                               round(max(o["shape"] for o in mem.values()), 3)],
                        elong=[round(min(elongs), 3), round(max(elongs), 3)],
                        end_feat=end_feat, end_feat_bar=end_feat_bar, zone_id=zone_id,
                        bar=bar, fail_bar=fail_bar, rel=None))
    for P in sorted(out, key=lambda x: x["size"]):                 # smaller objects attach to larger anchors (DAG)
        best = None
        for Q in out:
            if Q is P or Q["rel"] == P["id"]:
                continue
            if P["zone_id"] is not None and Q["zone_id"] is not None and P["zone_id"] != Q["zone_id"]:
                continue                                           # objects in different bins are independent
            both = [r for r in P["ends"] if r in Q["ends"]]
            if len(both) < max(3, len(P["ends"]) - 1):
                continue
            offs = [np.subtract(P["ends"][r], Q["ends"][r]).tolist() for r in both]
            spread = _loo(offs)
            if best is None or spread < best[0] - 1e-6 or (abs(spread - best[0]) <= 1e-6 and Q["size"] > best[3]):
                best = (spread, Q["id"], offs, Q["size"])
        end_pts = list(P["ends"].values())
        end_spread = max(_loo(end_pts), _scatter(end_pts))
        # Inside a taught ROI (bin/table), require genuinely rigid geometry (spread <= 0.05) so loose sorting piles
        # never invent spurious pairwise constraints while structured layouts (fork/knife next to plate) still do.
        max_rel = (min(0.05, 0.4 * end_spread) if P["zone_id"] is not None else 0.5 * end_spread)
        if best and end_spread >= 0.04 and best[0] < max_rel:
            if P["size"] <= best[3] + 0.02 or best[0] < 0.25 * end_spread:
                rel_bar = round(max(MARGIN * best[0], 0.5 * P["size"]), 3)
                P.update(rel=best[1], offs=best[2], bar=rel_bar, fail_bar=rel_bar)
    for P, p in zip(out, protos):                                  # ends where the same-looking thing stood at the
        runs = [r for r, o in p["members"].items()                 # start (the blue cup, a plate, the rack)?
                if o["moved"] and not o["lost"] and "S" in logs[r]]
        if len(runs) < 3:
            continue
        a = [_cell(logs[r]["S"], ctr(p["members"][r]["end"])) for r in runs]
        A = np.mean(a, 0)
        A /= max(float(np.linalg.norm(A)), 1e-8)
        if min(float(v @ A) for v in a) < MATCH_MIN:
            continue                                               # different things stood there: no anchor
        locs = {r: _locate(logs[r]["S"], A, logs[r].get("valid")) for r in runs}
        offs = [np.subtract(ctr(p["members"][r]["end"]), locs[r]).tolist() for r in runs]
        spread = _loo(offs)
        own = MARGIN * spread if P["rel"] is None else P["bar"]
        raw_ends = [P["ends"][str(r)] for r in runs]
        end_spread = max(_loo(raw_ends), _scatter(raw_ends))
        if end_spread >= 0.04 and spread < 0.5 * end_spread and MARGIN * spread < own + 1e-9:
            anc_bar = round(max(MARGIN * spread, 0.5 * P["size"]), 3)
            P.update(rel="anchor", anchor=A.tolist(), offs=offs, bar=anc_bar, fail_bar=anc_bar)
            looks = [_cell(logs[r]["E"], locs[r]) for r in runs if "E" in logs[r]]
            if len(looks) >= 3:                      # how that place looks at the end (the orange cup in the blue
                tot = np.sum(looks, 0)               # cup): position alone cannot tell "in" from "right beside"
                loo = [float(v @ ((tot - v) / max(float(np.linalg.norm(tot - v)), 1e-8))) for v in looks]
                B = tot / max(float(np.linalg.norm(tot)), 1e-8)
                end_bar = round(min(END_LOOK_CAP, 1.0 - MARGIN * max(1.0 - min(loo), 0.05)), 3)
                P.update(end_look=B.tolist(), end_bar=end_bar)
    spots = [(ctr(o["end"]), size(o["end"]), r) for r, L in enumerate(logs) for o in L["objects"]
             if not o["lost"] and (o["src"] == "back" or o["moved"])]
    worst = 0.0
    for p, s, r in spots:                                          # leave-one-out: new things land near another
        others = [dist(p, q) - 0.5 * (s + sq) for q, sq, rr in spots if rr != r]   # good run's new things
        if others:
            worst = max(worst, min(others))
    floor = 0.5 * float(np.median([s for _, s, _ in spots])) if spots else 0.05   # few runs: at least half a thing
    return dict(objects=out, n_runs=n_runs, has_zones=has_zones,
                spots=[[round(v, 3) for v in p] + [round(s, 3)] for p, s, _ in spots],
                extra_bar=round(max(MARGIN * max(worst, 0.0), floor), 3))


# ---------------------------------------------------------------- check
def check_objects(taught, log, zones=None, zone_failed=None):
    """One run's log against the taught objects (+ optional taught ROIs) -> failure & difference claims."""
    from scipy.optimize import linear_sum_assignment
    P = taught["objects"]
    nrun = taught["n_runs"]
    fps = log.get("fps", 10)
    z_fail = set(zone_failed or ())
    has_zones = zones is not None and len(zones) > 0
    t = lambda f: f"{f / fps:.1f} s"
    objs = [o for o in log["objects"] if o["src"] == "fwd" and float(o.get("score", 1.0)) >= EXTRA_SCORE]
    match = {}
    if P and objs:
        s_sim = np.zeros((len(objs), len(P)), np.float32)
        c_sim = np.zeros((len(objs), len(P)), np.float32)
        for i, o in enumerate(objs):
            for j, p in enumerate(P):
                s_sim[i, j], c_sim[i, j] = _match_score(o, p)
        for i, j in zip(*linear_sum_assignment(-c_sim)):
            if s_sim[i, j] >= min(P[j]["look_bar"], MATCH_MIN + 0.1):
                match[j] = objs[i]
    claims = []

    def add(kind, o, box, text, ev, f=None, ctype="failure"):
        claims.append(dict(kind=kind, box=[round(v, 3) for v in box], text=text, evidence=ev, type=ctype, frame=f,
                           track=o.get("path") if o else None, track_f=o.get("path_f") if o else None))

    all_end_boxes = [o["end"] for o in log["objects"] if not o["lost"]]
    switched = {id(o) for o in objs if _is_id_switch(o, objs)}

    for j, p in enumerate(P):
        o = match.get(j)
        if o is None:
            continue
        name = f"the {o['colour']} thing from {T.where(o['b0'])}"
        if p["moved"] >= 1.0 and not o["moved"]:
            if not o["lost"] and float(o.get("score", 1.0)) >= EXTRA_SCORE:
                add("NOT MOVED", o, o["b0"], f"{name} was never moved", f"it moved in all {p['n']} good runs")
            continue
        if not o["moved"] or p["moved"] < 0.5:            # only things good runs normally move have a learnt end
            continue
        if id(o) in switched:
            continue

        # Target ROI awareness ("Know the ROI"):
        # Free bin/rack targets (rel is None) pass anywhere inside their ROI;
        # rigid relative placements (rel is not None, e.g. fork relative to plate) still verify offset `d`.
        z_id = p.get("zone_id")
        in_roi = bool(z_id is not None and has_zones and z_id < len(zones) and _in_zone(o["end"], zones[z_id], dilate=0))
        near_roi = bool(z_id is not None and has_zones and z_id < len(zones) and _in_zone(o["end"], zones[z_id], dilate=1))
        in_passing_roi = in_roi and (z_id not in z_fail)
        use_roi_pass = in_roi and (p["rel"] is None)

        end = ctr(o["end"])
        look = 1.0
        if p["rel"] == "anchor" and "S" in log:
            loc = _locate(log["S"], p["anchor"], log.get("valid"))
            off = np.subtract(end, loc)
            d = min(dist(off, x) for x in p["offs"])
            where_ok = "on the same thing as in every good run (where it stood at the start)"
            if "end_look" in p and "E" in log:
                look = float(_cell(log["E"], loc) @ np.asarray(p["end_look"], np.float32))
        elif (p["rel"] not in (None, "anchor") and p["rel"] in match
              and not match[p["rel"]]["lost"] and id(match[p["rel"]]) not in switched):
            q = match[p["rel"]]
            qp = P[p["rel"]]
            q_zid = qp.get("zone_id")
            q_ok = (q_zid is None or not has_zones or q_zid >= len(zones)
                    or _in_zone(q["end"], zones[q_zid], dilate=1))
            if q_ok:
                off = np.subtract(end, ctr(q["end"]))
                d = min(dist(off, x) for x in p["offs"])
                where_ok = f"next to the {q['colour']} thing, as in every good run"
            else:
                d = min(dist(end, x) for x in p["ends"].values()) if p["ends"] else 0.0
                where_ok = f"in region {z_id + 1}" if z_id is not None else "where good runs put it"
        else:
            d = min(dist(end, x) for x in p["ends"].values()) if p["ends"] else 0.0
            where_ok = f"in region {z_id + 1}" if z_id is not None else "where good runs put it"

        # STILL HELD: only flag if NOT already placed inside its passing target ROI or within target bar.
        # If good runs also end with this object covered by the arm (e.g. wrist camera / arm attachment), skip it.
        if o["held"] and o.get("arm_cover", 1.0) >= HELD_COVER:
            if p["held_ok"]:
                continue
            if not in_passing_roi and d > p["bar"]:
                add("STILL HELD", o, o["end"], f"{name} is still in the gripper at the end",
                    "no good run ends holding it")
                continue

        # Placement check: free ROI landing counts as placed; external DROPPED requires a smooth high-conf track
        # whose target region also failed (catches cubes knocked off-table without flagging tracker occlusions).
        if use_roi_pass:
            if o["lost"] and (z_id in z_fail) and not _edge_sliver(o["end"]):
                add("DROPPED", o, o["end"], f"{name} was picked up at {t(o['f_move'])} and lost inside region {z_id + 1} "
                    f"at {t(o['f_lost'])}", f"region {z_id + 1} also failed end-state check", o["f_lost"])
                continue
        elif d > p["bar"]:
            if o["lost"]:
                if in_roi and (z_id in z_fail) and not _edge_sliver(o["end"]):
                    add("DROPPED", o, o["end"], f"{name} was picked up at {t(o['f_move'])} and lost inside region {z_id + 1} "
                        f"at {t(o['f_lost'])}", f"region {z_id + 1} also failed end-state check", o["f_lost"])
                elif ((z_id in z_fail) and float(o.get("score", 1.0)) >= DROP_SCORE
                      and _max_jump(o.get("path")) < DROP_MAX_JUMP
                      and o.get("b0") is not None and not _edge_sliver(o["b0"])):
                    add("DROPPED", o, o["end"], f"{name} was lost from view at {t(o['f_lost'])} "
                        f"(last seen {T.where(o['end'])}), never landed {where_ok}",
                        f"last seen {d:.2f} away while region {z_id + 1} failed end-state check", o["f_lost"])
                continue
            landed_z = _zone_of(o["end"], zones, dilate=0) if has_zones else None
            f_end = o.get("f_arrive")
            if landed_z is not None and z_id is not None and landed_z != z_id:
                add("WRONG TARGET", o, o["end"],
                    f"{name} was placed in region {landed_z + 1} ({T.where(o['end'])}), not region {z_id + 1}",
                    f"{d:.2f} away; good runs within {p['bar']:.2f} (leave-one-out)", f_end)
                continue
            fail_bar = float(p.get("fail_bar", SHIFT_MULT * p["bar"]))
            if (near_roi and p["rel"] is None and z_id not in z_fail) or (p["rel"] is None and d <= fail_bar):
                add("SLIGHT SHIFT", o, o["end"], f"{name} ends slightly off target ({T.where(o['end'])}), "
                    f"close to {where_ok}", f"{d:.2f} away (bar {p['bar']:.2f}, fail bar {fail_bar:.2f})",
                    f_end, ctype="difference")
                continue
            add("NOT PLACED", o, o["end"], f"{name} ends {T.where(o['end'])}, not {where_ok}",
                f"{d:.2f} away; good runs within {p['bar']:.2f} (leave-one-out)", f_end)
            continue

        if p["rel"] == "anchor" and look < p.get("end_bar", -1.0):
            add("NOT PLACED", o, o["end"], f"{name} ends right next to the thing it belongs in or on, but not in or "
                f"on it: at the end that place does not look as in the good runs",
                f"end look {look:.2f}; good runs at least {p['end_bar']:.2f} (leave-one-out)", o.get("f_arrive"))
            continue

        # Smart pose check: suppress on occluded objects / passing busy ROIs; use rotation-invariant elong + DINO
        if o["lost"] or in_passing_roi:
            continue
        partial_view = float(o.get("area_ratio", 1.0)) < 0.65
        touches_neighbor = any(_touches(o["end"], eb) and eb != o["end"] for eb in all_end_boxes)
        if partial_view and (touches_neighbor or in_roi):
            continue
        lo, hi = p["shape"]
        sh = float(o["shape"])
        sh_ratio = max(lo / max(sh, 1e-4), sh / max(hi, 1e-4))
        flipped = (lo > 1.25 and sh < 0.80) or (hi < 0.80 and sh > 1.25)
        e_lo, e_hi = p.get("elong", [min(max(lo, 1.0 / max(lo, 1e-4)), max(hi, 1.0 / max(hi, 1e-4))),
                                     max(max(lo, 1.0 / max(lo, 1e-4)), max(hi, 1.0 / max(hi, 1e-4)))])
        el = float(o.get("elong", max(sh, 1.0 / max(sh, 1e-4))))
        el_ratio = max(e_lo / max(el, 1e-4), el / max(e_hi, 1e-4))
        end_look_ok = True
        if p.get("end_feat") is not None and o.get("end_feat") is not None:
            ef_sim = float(np.asarray(o["end_feat"], np.float32) @ np.asarray(p["end_feat"], np.float32))
            end_look_ok = ef_sim >= float(p.get("end_feat_bar", 0.45))
        if (flipped and (not end_look_ok or sh_ratio >= 2.0)) or (el_ratio >= ELONG_FAIL_TOL and not end_look_ok):
            add("WRONG POSE", o, o["end"], f"{name} ends in the right place but its pose is unlike the good runs' "
                f"(lying instead of standing, or the other way round)",
                f"box h/w {sh:.2f} (good {lo:.2f}-{hi:.2f}), elong {el:.2f} (good {e_lo:.2f}-{e_hi:.2f})",
                o.get("f_arrive"))
        elif el_ratio >= ELONG_DIFF_TOL or (flipped and end_look_ok):
            add("POSE DIFF", o, o["end"], f"{name} ends at a slightly different angle or view than the good runs",
                f"box h/w {sh:.2f} (good {lo:.2f}-{hi:.2f}), elong {el:.2f} (good {e_lo:.2f}-{e_hi:.2f})",
                o.get("f_arrive"), ctype="difference")

    # Backward EXTRA objects: gate by confidence, persistence, border slivers, and passing ROI awareness
    for o in log["objects"]:
        if o["src"] != "back":
            continue
        if float(o.get("score", 1.0)) < EXTRA_SCORE or int(o.get("track_len", 99)) < 3 or _edge_sliver(o["end"]):
            continue
        if has_zones:
            bz = _zone_of(o["end"], zones, dilate=0)
            if bz is not None and bz not in z_fail:
                continue                                           # arrived inside a passing receiving ROI
        c = ctr(o["end"])
        d = min((dist(c, x[:2]) - 0.5 * (size(o["end"]) + x[2]) for x in taught["spots"]), default=1.0)
        if d > taught["extra_bar"]:
            add("EXTRA", o, o["end"], f"a {o['colour']} thing lands {T.where(o['end'])} at {t(o['f_move'])}; "
                f"no good run leaves anything there", f"{d:.2f} from the nearest place good runs put things "
                f"(bar {taught['extra_bar']:.2f}, leave-one-out over {nrun} good runs)", o["f_move"])
    return claims
