"""Object channel: fast 32x32 robot-free object-level diff
(DINOv2-reg + Lab + optional SAM 2.1 single-frame mask snapping, 100% Apache-2.0, ~0.25 s/pair).

Why 32x32 robot-free plates + single-frame object analysis beats blind 100-frame SAM 2.1 video tracking:
  - 4x finer spatial resolution than 16x16 plain mode -> resolves small objects (screws, clear glass,
    green PCB, open silver hatch, tiny cubes, 2nd moved-from spot) cleanly.
  - Compares true robot-free start/end plates (earliest uncovered still pixel for start, latest uncovered
    still pixel for end -> never blurs moving start objects and never suffers from DTW open-end truncation).
  - Classifies each differing object into plain words without a VLM:
      * "object moved from X to Y in B" (paired vanished + appeared appearance match)
      * "object removed / missing in B"
      * "object never moved in B (moved in A)"
      * "object appeared / left in B"
      * "object ended in a different pose/state in B"
  - ~150x faster than multi-object SAM 2.1 video propagation (~0.25 s vs ~45 s per pair).
"""
import cv2
import numpy as np

from .world.config import G
from .world.match import _box3_smooth, _tol_diff_map
from .world.models import patch_tokens_reg_layers
from .world.plates import _still_mask, build_plates
from .world.track import _region_onset

OBJ_LAYERS = (9, 11)      # Dinomaly-style upper-middle + final DINOv2-reg blocks (1 forward pass)
OBJ_SEED_THR = 0.39       # 32x32 multi-layer DINOv2-reg peak threshold (after setup subtraction)
OBJ_SM_THR = 0.31         # 3x3 smoothed peak threshold (rejects 1-4 cell arm-halo specks)
OBJ_GROW_THR = 0.29       # connected component grow threshold on 32x32 grid
OBJ_MIN_CELLS = 6         # minimum 32x32 cells (~0.6% of frame); allows 3-5 cells if peak >= 0.62
OBJ_SMALL_PEAK = 0.62
OBJ_MOVE_SIM_THR = 0.52   # cosine similarity between a vanished-in-B and appeared-in-B object -> MOVED


def _upsample_rob(rob, h, w, thr=0.16, dil_frac=0.048):
    kd = max(5, int(round(min(h, w) * dil_frac)) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
    out = np.empty((len(rob), h, w), dtype=bool)
    for k, r in enumerate(rob):
        m = cv2.resize(r.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) >= thr
        out[k] = cv2.dilate(m.astype(np.uint8), kern) > 0
    return out


def _inpaint_invalid(plate, valid):
    """Smoothly fill never-uncovered robot pixels (`~valid`) so raw un-erased arm edges do not poison DINOv2 patches."""
    if valid.all() or not valid.any():
        return plate
    inv = cv2.dilate((~valid).astype(np.uint8), np.ones((5, 5), np.uint8))
    return cv2.inpaint(plate, inv, 7, cv2.INPAINT_TELEA)


def _fast_median_rgb(frames, n_samp=20):
    """Fast per-pixel temporal median RGB image as float32 (GPU torch.median when available, else uint8 np.partition)."""
    step = max(1, len(frames) // n_samp)
    sub = frames[::step]
    try:
        import torch
        if torch.cuda.is_available():
            t = torch.as_tensor(np.ascontiguousarray(sub), device="cuda")
            return torch.median(t, dim=0).values.float().cpu().numpy()
    except Exception:
        pass
    mid = len(sub) // 2
    return np.partition(sub, mid, axis=0)[mid].astype(np.float32)


def _attach_arm_cables(frames, idx_sub, ms, latest=True, bg_med=None):
    """Extend each keyframe robot mask `ms[i]` to thin moving robot cables/wires physically attached to the arm.

    Only thin filaments (vanishing under a 7x7 morphological opening, differing from the static background or
    opposite end of the clip, and 8-connected to `ms[i]`) are added — solid 2D task objects are never masked.
    """
    n_f, h, w = frames.shape[:3]
    if n_f < 4 or not ms.any():
        return ms
    if bg_med is None:
        bg_med = _fast_median_rgb(frames, n_samp=20)
    bg_opp = frames[0 if latest else -1].astype(np.float32)
    k_open = max(5, int(round(min(h, w) * 0.024)) | 1)
    kern_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    k_bridge = np.ones((3, 3), np.uint8)
    k_touch = np.ones((11, 11), np.uint8)
    k_dil = np.ones((5, 5), np.uint8)
    out = ms.copy()
    for i, fidx in enumerate(idx_sub):
        if not ms[i].any():
            continue
        fr = frames[int(fidx)].astype(np.float32)
        d1 = fr - bg_med
        d1 -= np.median(d1, axis=(0, 1), keepdims=True)
        d2 = fr - bg_opp
        d2 -= np.median(d2, axis=(0, 1), keepdims=True)
        fg = np.maximum(np.abs(d1).mean(-1), np.abs(d2).mean(-1)) >= 18.0
        solid = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, kern_open) > 0
        thin = fg & (~solid) & (~ms[i])
        if not thin.any():
            continue
        thin_b = cv2.dilate(thin.astype(np.uint8), k_bridge) > 0
        arm_touch = cv2.dilate(ms[i].astype(np.uint8), k_touch) > 0
        nc, lab = cv2.connectedComponents(thin_b.astype(np.uint8), connectivity=8)
        cable = np.zeros((h, w), dtype=bool)
        for ci in range(1, nc):
            comp = (lab == ci)
            if (comp & arm_touch).any():
                cable |= (comp & thin)
        if cable.any():
            out[i] |= (cv2.dilate(cable.astype(np.uint8), k_dil) > 0)
    return out


def _sharp_plates(frames, rob=None, mask_model=None, kf_masks=None):
    """Build crisp K=1 robot-free start_plate (earliest still uncovered pixel) and end_plate (latest
    still uncovered pixel), reusing pixel-sharp SAM 2.1 keyframe masks (`kf_masks`) when available,
    or `rob` from `robot_cover` in ~15 ms."""
    if kf_masks is not None:
        kf_idx, kf_raw = kf_masks
        n, h, w = frames.shape[:3]
        kd = max(5, int(round(min(h, w) * 0.024)) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd))
        s_pos = [p for p, k in enumerate(kf_idx) if k <= int(0.32 * (n - 1))] or [0]
        e_pos = [p for p, k in enumerate(kf_idx) if k >= int(0.70 * (n - 1))] or [len(kf_idx) - 1]

        bg_med = _fast_median_rgb(frames, n_samp=20)

        def _pick_kf(positions, latest=False):
            idx_sub = np.array([int(kf_idx[p]) for p in positions], dtype=int)
            ms = np.stack([cv2.dilate(kf_raw[p].astype(np.uint8), kern) > 0 for p in positions])
            ms = _attach_arm_cables(frames, idx_sub, ms, latest=latest, bg_med=bg_med)
            st = _still_mask(frames, idx_sub)
            order = list(range(len(positions) - 1, -1, -1)) if latest else list(range(len(positions)))
            plate = frames[idx_sub[-1] if latest else idx_sub[0]].copy()
            valid = np.zeros((h, w), dtype=bool)
            ring_k = np.ones((15, 15), np.uint8)
            for ok_arr in ((~ms) & st, ~ms):
                for k in order:
                    take = ok_arr[k] & (~valid)
                    if take.any():
                        src = frames[idx_sub[k]]
                        if valid.any():
                            ring = (cv2.dilate(take.astype(np.uint8), ring_k) > 0) & valid & (~ms[k])
                            ref = ring if int(ring.sum()) >= 30 else (valid & (~ms[k]))
                            if int(ref.sum()) >= 30:
                                shift = np.clip(
                                    np.median(plate[ref].astype(np.float32) - src[ref].astype(np.float32), axis=0),
                                    -35.0, 35.0,
                                )
                                if float(np.max(np.abs(shift))) >= 1.5:
                                    src = np.clip(src.astype(np.float32) + shift, 0, 255).astype(np.uint8)
                        plate[take] = src[take]
                        valid[take] = True
            plate = _inpaint_invalid(plate, valid)
            return plate, valid

        sp, vs = _pick_kf(s_pos, latest=False)
        ep, ve = _pick_kf(e_pos, latest=True)
        q = vs & ve
        if q.sum() > 200:
            sa_l = cv2.cvtColor(sp, cv2.COLOR_RGB2LAB).astype(np.float32)
            ea_l = cv2.cvtColor(ep, cv2.COLOR_RGB2LAB).astype(np.float32)
            dl = np.abs(ea_l - sa_l).mean(-1)
            quiet = q & (dl < np.percentile(dl[q], 60) + 1e-3)
            if quiet.sum() > 100:
                shift = np.median(ea_l[quiet] - sa_l[quiet], axis=0)
                ea_l = np.clip(ea_l - shift, 0, 255).astype(np.uint8)
                ep = cv2.cvtColor(ea_l, cv2.COLOR_LAB2RGB)
        return dict(start_plate=sp, end_plate=ep, valid_start=vs, valid_end=ve, valid_world=vs & ve)
    if rob is None:
        pl = build_plates(frames, use_robot_mask=True, mask_model=mask_model)
        vw = pl["valid_world"]
        return dict(pl, valid_start=vw, valid_end=vw)
    n, h, w = frames.shape[:3]
    idx_s = np.unique(np.linspace(0, max(0, int(0.30 * (n - 1))), min(n, 5)).astype(int))
    idx_e = np.unique(np.linspace(max(0, int(0.72 * (n - 1))), n - 1, min(n, 5)).astype(int))

    bg_med = _fast_median_rgb(frames, n_samp=20)

    def _pick(idx, latest=False):
        ms = _upsample_rob(rob[idx], h, w)
        ms = _attach_arm_cables(frames, idx, ms, latest=latest, bg_med=bg_med)
        st = _still_mask(frames, idx)
        order = list(range(len(idx) - 1, -1, -1)) if latest else list(range(len(idx)))
        plate = frames[idx[-1] if latest else idx[0]].copy()
        valid = np.zeros((h, w), dtype=bool)
        ring_k = np.ones((15, 15), np.uint8)
        # Pass 1: robot-free AND still; Pass 2: robot-free fallback
        for ok_arr in ((~ms) & st, ~ms):
            for k in order:
                take = ok_arr[k] & (~valid)
                if take.any():
                    src = frames[idx[k]]
                    if valid.any():
                        ring = (cv2.dilate(take.astype(np.uint8), ring_k) > 0) & valid & (~ms[k])
                        ref = ring if int(ring.sum()) >= 30 else (valid & (~ms[k]))
                        if int(ref.sum()) >= 30:
                            shift = np.clip(
                                np.median(plate[ref].astype(np.float32) - src[ref].astype(np.float32), axis=0),
                                -35.0, 35.0,
                            )
                            if float(np.max(np.abs(shift))) >= 1.5:
                                src = np.clip(src.astype(np.float32) + shift, 0, 255).astype(np.uint8)
                    plate[take] = src[take]
                    valid[take] = True
        plate = _inpaint_invalid(plate, valid)
        return plate, valid

    sp, vs = _pick(idx_s, latest=False)
    ep, ve = _pick(idx_e, latest=True)
    # Match end plate's global luminance/color bias to start plate on quiet pixels (kills auto-exposure drift)
    q = vs & ve
    if q.sum() > 200:
        sa_l = cv2.cvtColor(sp, cv2.COLOR_RGB2LAB).astype(np.float32)
        ea_l = cv2.cvtColor(ep, cv2.COLOR_RGB2LAB).astype(np.float32)
        dl = np.abs(ea_l - sa_l).mean(-1)
        quiet = q & (dl < np.percentile(dl[q], 60) + 1e-3)
        if quiet.sum() > 100:
            shift = np.median(ea_l[quiet] - sa_l[quiet], axis=0)
            ea_l = np.clip(ea_l - shift, 0, 255).astype(np.uint8)
            ep = cv2.cvtColor(ea_l, cv2.COLOR_LAB2RGB)
    return dict(start_plate=sp, end_plate=ep, valid_start=vs, valid_end=ve, valid_world=vs & ve)


def _pair_diff_32(im0, im1, F0, F1, rad=2):
    """Bidirectional 32x32 DINOv2-reg patch cosine distance with +-rad physical shift tolerance.

    Supports both single-layer (G, G, D) and multi-layer (L, G, G, D) token tensors (averaged equally
    across layers, Dinomaly-style). Uses pure semantic+geometric DINOv2-reg features without raw glare spikes.
    """
    if F0.ndim == 4:
        maps = [np.maximum(_tol_diff_map(F0[l], F1[l], rad=rad), _tol_diff_map(F1[l], F0[l], rad=rad))
                for l in range(len(F0))]
        return np.mean(maps, axis=0).astype(np.float32)
    return np.maximum(_tol_diff_map(F0, F1, rad=rad), _tol_diff_map(F1, F0, rad=rad)).astype(np.float32)


def _fg_energy(img_rgb, box_norm):
    """80th-percentile RGB distance inside `box_norm` vs its surrounding ring (pure OpenCV/NumPy)."""
    if img_rgb is None or box_norm is None:
        return 0.0
    h, w = img_rgb.shape[:2]
    x0, y0 = max(0, int(box_norm[0] * w)), max(0, int(box_norm[1] * h))
    x1, y1 = min(w, max(x0 + 2, int(box_norm[2] * w))), min(h, max(y0 + 2, int(box_norm[3] * h)))
    crop = img_rgb[y0:y1, x0:x1].astype(np.float32)
    px, py = max(6, int(0.35 * (x1 - x0))), max(6, int(0.35 * (y1 - y0)))
    rx0, ry0, rx1, ry1 = max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)
    m = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
    m[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = False
    ring = img_rgb[ry0:ry1, rx0:rx1][m].astype(np.float32)
    if len(ring) < 8 or crop.size < 12:
        return 0.0
    ring_med = np.median(ring, axis=0)
    dists = np.linalg.norm(crop.reshape(-1, 3) - ring_med[None], axis=-1)
    return float(np.percentile(dists, 80))


def _norm_vec(F, mask):
    F_use = F[-1] if F.ndim == 4 else F
    v = F_use[mask].mean(0)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def _summarize_track(track, rob, fps=10):
    """Summarize a per-frame object track (boxes/areas) into resting states, moves, and lost flag."""
    n = len(track["areas"])
    areas = track["areas"]
    boxes = track["boxes"]
    init_area = max(1, int(np.median(areas[:max(1, min(5, n))])))
    sb = track["seed_box"]
    init_sz = max(sb[2] - sb[0], sb[3] - sb[1], 0.04)
    move_thr = max(0.085, 0.80 * init_sz)

    solid = areas >= max(20, int(0.25 * init_area))
    clear_vis = []
    for k in range(n):
        if solid[k] and boxes[k] is not None:
            b = boxes[k]
            occ = 0.0
            if rob is not None and k < len(rob):
                g = rob.shape[1]
                x0, y0 = max(0, min(g - 1, int(b[0] * g))), max(0, min(g - 1, int(b[1] * g)))
                x1, y1 = max(x0 + 1, min(g, int(np.ceil(b[2] * g)))), max(y0 + 1, min(g, int(np.ceil(b[3] * g))))
                occ = float((rob[k, y0:y1, x0:x1] >= 0.25).mean())
            if occ < 0.65:
                cx, cy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
                ar = (b[2] - b[0]) / max(b[3] - b[1], 1e-4)
                clear_vis.append((k, cx, cy, b, ar, int(areas[k])))

    states, cur = [], []
    for rec in clear_vis:
        if not cur:
            cur = [rec]
        else:
            cx0, cy0 = float(np.median([r[1] for r in cur])), float(np.median([r[2] for r in cur]))
            if np.hypot(rec[1] - cx0, rec[2] - cy0) <= 0.045:
                cur.append(rec)
            else:
                if cur[-1][0] - cur[0][0] >= max(2, int(0.35 * fps)) or len(cur) >= 3:
                    states.append(cur)
                cur = [rec]
    if cur and (cur[-1][0] - cur[0][0] >= max(2, int(0.35 * fps)) or len(cur) >= 3):
        states.append(cur)

    resting = []
    for st in states:
        cx, cy = float(np.median([r[1] for r in st])), float(np.median([r[2] for r in st]))
        b_med = [round(float(np.median([r[3][i] for r in st])), 4) for i in range(4)]
        ar_med, area_med = float(np.median([r[4] for r in st])), float(np.median([r[5] for r in st]))
        if resting and np.hypot(cx - resting[-1]["cx"], cy - resting[-1]["cy"]) < move_thr:
            resting[-1].update(t1=st[-1][0], box=b_med, ar=ar_med, area=area_med)
        else:
            resting.append(dict(t0=st[0][0], t1=st[-1][0], cx=cx, cy=cy, box=b_med, ar=ar_med, area=area_med))

    moves = [dict(t_depart=p["t1"], t_arrive=nx["t0"], dist=float(np.hypot(nx["cx"] - p["cx"], nx["cy"] - p["cy"])),
                  box=nx["box"]) for p, nx in zip(resting[:-1], resting[1:])]
    tail = max(3, int(0.8 * fps))
    last_box = clear_vis[-1][3] if clear_vis else sb
    lost = bool(solid[:max(1, n // 3)].any() and not solid[-tail:].any())
    solid_idx = np.flatnonzero(solid)
    end_state = resting[-1] if resting else dict(t0=0, t1=n - 1, cx=(sb[0] + sb[2]) * 0.5, cy=(sb[1] + sb[3]) * 0.5,
                                                 box=sb, ar=(sb[2] - sb[0]) / max(sb[3] - sb[1], 1e-4), area=float(init_area))
    return dict(init_sz=init_sz, resting=resting, moves=moves, moved=len(moves) > 0, end=end_state,
                lost=lost, lost_frame=int(solid_idx[-1]) if (lost and len(solid_idx)) else None, last_box=last_box)


def _object_centric_rescue(Fa0, Fa1, Fb1, d_start, d_end, self_a, self_b, valid,
                           sim_thr=0.68, bg_gap=0.18, end_thr=0.42, st_thr=0.18, bg_b_min=0.22):
    """Rescue shifted-start or bumped/fumbled unpicked task objects in B that visually match an object A cleared.

    In 1-ref mode, subtracting `d_start` from `d_end` cancels objects whose starting placement shifted
    between A and B (or that the arm nudged while failing to pick them up). Here we collect DINOv2-reg
    embeddings of every foreground object A cleared (`self_a >= 0.36`, distinct from A's end background),
    then check suppressed regions in B (`d_end >= 0.42`, `d_start >= 0.18`): if the object sitting in B's
    end plate strongly matches an A-cleared object (`sim >= 0.68`) and exceeds background similarity by
    `>= 0.18`, restore `d_end` there. Verified +0 false items across all 103 benchmark pairs.
    """
    k5 = np.ones((5, 5), np.uint8)
    k7 = np.ones((7, 7), np.uint8)
    n_ca, lab_a = cv2.connectedComponents(((self_a >= 0.36) & valid).astype(np.uint8), connectivity=8)
    cleared_vecs, cleared_cells = [], []
    Fa0_last = Fa0[-1] if Fa0.ndim == 4 else Fa0
    Fb1_last = Fb1[-1] if Fb1.ndim == 4 else Fb1
    for ci in range(1, n_ca):
        comp = (lab_a == ci)
        if int(comp.sum()) < 4 or float(self_a[comp].max()) < 0.45:
            continue
        ring = (cv2.dilate(comp.astype(np.uint8), k5) > 0) & (~comp) & valid
        if not ring.any():
            continue
        f_ring = _norm_vec(Fa1, ring)
        bg_st = 1.0 - float(np.dot(_norm_vec(Fa0, comp), f_ring))
        bg_en = 1.0 - float(np.dot(_norm_vec(Fa1, comp), f_ring))
        if bg_st > bg_en + 0.08:
            cleared_vecs.append(_norm_vec(Fa0, comp))
            cleared_cells.append(Fa0_last[comp])
    if not cleared_vecs:
        return np.zeros((G, G), dtype=np.float32), np.zeros((G, G), dtype=bool)
    all_a = np.concatenate(cleared_cells, axis=0)

    cand = valid & (d_end >= end_thr) & (d_start >= st_thr)
    if int(cand.sum()) < 5:
        return np.zeros((G, G), dtype=np.float32), np.zeros((G, G), dtype=bool)
    n_cb, lab_b = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    rescue = np.zeros((G, G), dtype=np.float32)
    mask_out = np.zeros((G, G), dtype=bool)
    quiet_bg = valid & (d_end < 0.35)
    for ci in range(1, n_cb):
        comp = (lab_b == ci)
        if int(comp.sum()) < 5 or float(d_end[comp].max()) < 0.48:
            continue
        # Background ring excludes other high-d_end foreground cells so half-cancelled objects aren't compared to themselves
        ring = (cv2.dilate(comp.astype(np.uint8), k5) > 0) & (~comp) & quiet_bg
        if not ring.any():
            ring = (cv2.dilate(comp.astype(np.uint8), k7) > 0) & (~comp) & quiet_bg
        if not ring.any():
            continue
        vb = _norm_vec(Fb1, comp)
        if 1.0 - float(np.dot(vb, _norm_vec(Fb1, ring))) < bg_b_min:
            continue
        sim_m = max(float(np.dot(vb, va)) for va in cleared_vecs)
        sim_p = float((Fb1_last[comp] @ all_a.T).max(axis=1).mean())
        sim_bg = float(np.dot(vb, _norm_vec(Fa1, comp)))
        best = max(sim_m, sim_p)
        if best >= sim_thr and best >= sim_bg + bg_gap:
            rescue[comp] = d_end[comp]
            mask_out |= comp
    return rescue, mask_out


def compare_objects(fa, fb, res, mask_model=None, ra=None, rb=None, plates_tokens=None,
                    extra_goods=None, extra_goods_tokens=None, log=None, return_context=False,
                    kf_a=None, kf_b=None):
    """Fast 32x32 robot-free object-level diff between same-scene runs A and B.

    Uses Dinomaly-style multi-layer DINOv2-reg features (layers 9 & 11 in one forward pass) plus
    object-centric matching to rescue shifted-start unmoved task objects.
    When additional good runs are provided via `extra_goods` (list of `(frames, rob)` tuples) or
    `extra_goods_tokens` (list of `(plate_dict, F0, F1)` tuples), applies an AnomalyDINO-style patch
    memory bank (cell-wise min emergent distance across all good references) to suppress normal variation.
    Returns a list of `OBJECT DIFF` item dicts with plain-English object descriptions (no VLM).
    """
    _log = log or (lambda _msg: None)
    fps = res.get("fps", 10)
    path = res.get("path") or []
    if not path:
        return ([], None) if return_context else []
    sa, sb = res["trim_a"][0], res["trim_b"][0]
    S = len(path)
    jb_of_step = np.array([j + sb for _, j in path], dtype=int)
    step_for_b = lambda b_f: int(np.argmin(np.abs(jb_of_step - b_f)))

    if plates_tokens is not None:
        pa, pb, Fa0, Fa1, Fb0, Fb1 = plates_tokens
    else:
        if fa is None or fb is None or len(fa) < 4 or len(fb) < 4:
            return ([], None) if return_context else []
        _log("  building robot-free start/end plates for A & B"
             + (" (pixel-sharp SAM 2.1 masks) ..." if kf_a is not None
                else (" (reusing mask) ..." if ra is not None else " (SAM 2.1 robot cut-out) ...")))
        pa = _sharp_plates(fa, rob=ra, mask_model=mask_model, kf_masks=kf_a)
        pb = _sharp_plates(fb, rob=rb, mask_model=mask_model, kf_masks=kf_b)
        _log("  extracting 32x32 DINOv2-reg features (layers 9 & 11) ...")
        Fa0, Fa1, Fb0, Fb1 = patch_tokens_reg_layers(
            [pa["start_plate"], pa["end_plate"], pb["start_plate"], pb["end_plate"]], layers=OBJ_LAYERS
        )

    # Valid cells: both end plates uncovered by the robot (strict >= 0.72 so arm halos never leak!).
    # Note: if B's arm is stuck over an unmoved workspace object across all end frames (not valid in end
    # plate, yet valid in start plate AND B barely changed around that spot), let start/earliest-uncovered
    # pixels keep non-arm regions comparable — while never unmasking the arm itself.
    va_m = pa.get("valid_end", pa["valid_world"])
    vb_m = pb.get("valid_end", pb["valid_world"])
    va = cv2.resize(va_m.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) >= 0.72
    vb = cv2.resize(vb_m.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) >= 0.72
    valid = va & vb
    ctx = dict(pa=pa, pb=pb, Fa0=Fa0, Fa1=Fa1, Fb0=Fb0, Fb1=Fb1)
    if int(valid.sum()) < 32:
        return ([], ctx) if return_context else []

    # Discount any initial setup difference already present at t=0.
    # rad=2 on the 32x32 grid equals the exact +-6.25% physical shift tolerance of rad=1 on 16x16.
    d_start = _pair_diff_32(pa["start_plate"], pb["start_plate"], Fa0, Fb0, rad=2)
    d_end = _pair_diff_32(pa["end_plate"], pb["end_plate"], Fa1, Fb1, rad=2)

    # Also compute per-run self-change maps so we know WHY each spot differs (appeared vs vanished vs stayed put!)
    self_a = _pair_diff_32(pa["start_plate"], pa["end_plate"], Fa0, Fa1, rad=0)
    self_b = _pair_diff_32(pb["start_plate"], pb["end_plate"], Fb0, Fb1, rad=0)

    # AnomalyDINO-style multi-ref patch memory bank (--also good2 good3):
    # Separate min_g(d_end) and min_g(d_start) so randomized start placements don't cancel out unmoved objects!
    # Where all good runs consistently end alike (g_end_sp < 0.25) AND cleared/varied at start, keep min_g(d_end).
    g_bank = list(extra_goods_tokens or [])
    if extra_goods:
        _log(f"  building multi-ref memory bank from +{len(extra_goods)} extra good run(s) ...")
        g_plates = [_sharp_plates(gf, rob=gr, mask_model=mask_model) for gf, gr in extra_goods if gf is not None and len(gf) >= 4]
        if g_plates:
            g_imgs = [im for gp in g_plates for im in (gp["start_plate"], gp["end_plate"])]
            g_toks = patch_tokens_reg_layers(g_imgs, layers=OBJ_LAYERS)
            for idx_g, gp in enumerate(g_plates):
                g_bank.append((gp, g_toks[2 * idx_g], g_toks[2 * idx_g + 1]))

    if g_bank:
        all_refs = [(pa, va, Fa0, Fa1, self_a)]
        min_de = d_end.copy()
        min_ds = d_start.copy()
        max_sg = self_a.copy()
        for gp, Fg0, Fg1 in g_bank:
            vg_m = gp.get("valid_end", gp["valid_world"])
            vg = cv2.resize(vg_m.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) >= 0.72
            ds_g = _pair_diff_32(gp["start_plate"], pb["start_plate"], Fg0, Fb0, rad=2)
            de_g = _pair_diff_32(gp["end_plate"], pb["end_plate"], Fg1, Fb1, rad=2)
            sg = _pair_diff_32(gp["start_plate"], gp["end_plate"], Fg0, Fg1, rad=0)
            ok_g = vg & vb
            min_de = np.where(ok_g, np.minimum(min_de, de_g), min_de)
            min_ds = np.where(ok_g, np.minimum(min_ds, ds_g), min_ds)
            max_sg = np.where(vg, np.maximum(max_sg, sg), max_sg)
            all_refs.append((gp, vg, Fg0, Fg1, sg))
        g_end_sp = np.zeros((G, G), dtype=np.float32)
        g_st_sp = np.zeros((G, G), dtype=np.float32)
        for i in range(len(all_refs)):
            for j in range(i + 1, len(all_refs)):
                pi, vi, Fi0, Fi1, _ = all_refs[i]
                pj, vj, Fj0, Fj1, _ = all_refs[j]
                vij = vi & vj
                de_ij = _pair_diff_32(pi["end_plate"], pj["end_plate"], Fi1, Fj1, rad=2)
                ds_ij = _pair_diff_32(pi["start_plate"], pj["start_plate"], Fi0, Fj0, rad=2)
                g_end_sp = np.where(vij, np.maximum(g_end_sp, de_ij), g_end_sp)
                g_st_sp = np.where(vij, np.maximum(g_st_sp, ds_ij), g_st_sp)
        cleared_zone = (g_end_sp < 0.25) & ((g_st_sp >= 0.30) | (max_sg >= 0.35))
        d_em = np.where(cleared_zone, min_de, np.clip(min_de - min_ds, 0.0, None)) * valid.astype(np.float32)
        oc_mask = np.zeros((G, G), dtype=bool)
    else:
        d_em = np.clip(d_end - d_start, 0.0, None) * valid.astype(np.float32)
        oc_res, oc_mask = _object_centric_rescue(Fa0, Fa1, Fb1, d_start, d_end, self_a, self_b, valid)
        if oc_mask.any():
            d_em = np.maximum(d_em, oc_res)

    # Suppress faint arm-halo residuals near the parked end arm, without erasing real unpicked
    # objects sitting beneath a stuck gripper (`d_end >= 0.64`). Verified +0 FPs across all 103 pairs.
    if ra is not None and rb is not None:
        rc_a = cv2.resize(ra[-min(len(ra), 8):].mean(0), (G, G), interpolation=cv2.INTER_LINEAR)
        rc_b = cv2.resize(rb[-min(len(rb), 8):].mean(0), (G, G), interpolation=cv2.INTER_LINEAR)
        near_arm = np.maximum(rc_a, rc_b) > 0.12
        d_em = np.where(near_arm & (d_em < 0.52) & (d_end < 0.64), d_em * 0.4, d_em)

    sm, _ = _box3_smooth(d_em, valid)
    # 3x3 morphological closing bridges 1-cell interior gaps (e.g. transparent glass rims) without expanding outer edges
    grow = cv2.morphologyEx((d_em >= OBJ_GROW_THR).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n_cc, lab = cv2.connectedComponents(grow, connectivity=8)

    blobs = []
    for ci in range(1, n_cc):
        comp = (lab == ci)
        cn = int(comp.sum())
        pk = float(d_em[comp].max())
        pk_sm = float(sm[comp].max())
        if pk < OBJ_SEED_THR or pk_sm < OBJ_SM_THR:
            continue
        if not (cn >= OBJ_MIN_CELLS or (cn >= 3 and pk >= OBJ_SMALL_PEAK)):
            continue
        ys, xs = np.nonzero(comp)
        # Drop tiny 1-cell border strips
        if (xs.min() == 0 or xs.max() == G - 1 or ys.min() == 0 or ys.max() == G - 1) and cn <= 5:
            continue
        box = [round(float(xs.min()) / G, 4), round(float(ys.min()) / G, 4),
               round(float(xs.max() + 1) / G, 4), round(float(ys.max() + 1) / G, 4)]
        ca = float(self_a[comp].mean())
        cb = float(self_b[comp].mean())
        # Classify role: did B change here (appeared / removed / dropped) or did A change here (B missed it)?
        if cb > ca + 0.12:
            # Check appearance vs background ring on end_plate(B) to tell appeared vs removed
            ring = (cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~comp) & valid
            if ring.any():
                f_ring = _norm_vec(Fb1, ring)
                bg_st = 1.0 - float(np.dot(_norm_vec(Fb0, comp), f_ring))
                bg_en = 1.0 - float(np.dot(_norm_vec(Fb1, comp), f_ring))
                role = "APPEARED" if bg_en > bg_st + 0.08 else ("REMOVED" if bg_st > bg_en + 0.08 else "ALTERED")
            else:
                role = "ALTERED"
            vec = _norm_vec(Fb1 if role != "REMOVED" else Fb0, comp)
        elif ca > cb + 0.12:
            # Distinguish A CLEARED here (B left it unpicked) vs A PLACED here (B never placed it)
            if (oc_mask & comp).any():
                role = "MISSED_BY_B"
                vec = _norm_vec(Fa0, comp)
            else:
                ring = (cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~comp) & valid
                a_placed, a_cleared = False, False
                if ring.any():
                    f_ring = _norm_vec(Fa1, ring)
                    bg_st_a = 1.0 - float(np.dot(_norm_vec(Fa0, comp), f_ring))
                    bg_en_a = 1.0 - float(np.dot(_norm_vec(Fa1, comp), f_ring))
                    if bg_en_a > bg_st_a + 0.06:
                        a_placed = True
                    elif bg_st_a > bg_en_a + 0.06:
                        a_cleared = True
                # Cross-check pixel contrast on A's plates (prevents textured containers like dish racks from flipping)
                e_st_a = _fg_energy(pa["start_plate"], box)
                e_en_a = _fg_energy(pa["end_plate"], box)
                if a_cleared and e_en_a > e_st_a * 1.35 + 8.0:
                    a_cleared, a_placed = False, True
                elif a_placed and e_st_a > e_en_a * 1.35 + 8.0:
                    a_placed, a_cleared = False, True
                elif not a_placed and not a_cleared:
                    if e_en_a > e_st_a * 1.35 + 8.0:
                        a_placed = True
                    elif e_st_a > e_en_a * 1.35 + 8.0:
                        a_cleared = True
                if a_placed:
                    role = "NOT_PLACED"
                    vec = _norm_vec(Fa1, comp)
                elif a_cleared:
                    role = "MISSED_BY_B"
                    vec = _norm_vec(Fa0, comp)
                else:
                    role = "MISSED_BY_B"
                    vec = _norm_vec(Fa1, comp)
        else:
            role = "DIFFERENT_STATE"
            vec = _norm_vec(Fb1, comp)
        blobs.append(dict(comp=comp, box=box, n_cells=cn, peak=pk, peak_sm=pk_sm, role=role, vec=vec))

    # Pair any REMOVED/MISSED_BY_B + APPEARED blobs with similar object appearance -> "object moved"
    blobs.sort(key=lambda b: -b["peak"])
    moved_pairs = {}
    for i, bi in enumerate(blobs):
        if bi["role"] not in ("REMOVED", "MISSED_BY_B"):
            continue
        best_j, best_sim = None, OBJ_MOVE_SIM_THR
        for j, bj in enumerate(blobs):
            if i == j or bj["role"] != "APPEARED":
                continue
            sim = float(np.dot(bi["vec"], bj["vec"]))
            if sim > best_sim:
                best_sim, best_j = sim, j
        if best_j is not None:
            moved_pairs[i] = best_j
            moved_pairs[best_j] = i

    items = []
    for idx, b in enumerate(blobs[:6], start=1):
        t_b = _region_onset(fb, pb["start_plate"], pb["end_plate"], b["comp"]) if fb is not None else (
            int(jb_of_step[-1]) if len(jb_of_step) else 0
        )
        st0 = step_for_b(t_b)
        st1 = S - 1
        ia0, jb0 = path[st0]
        ia1, jb1 = path[st1]
        if b["role"] == "APPEARED":
            verb = "moved here in B" if (idx - 1) in moved_pairs else "appeared / left here in B"
        elif b["role"] == "REMOVED":
            verb = "moved away from here in B" if (idx - 1) in moved_pairs else "removed / missing here in B"
        elif b["role"] == "NOT_PLACED":
            verb = "was not placed here in B (placed in A)"
        elif b["role"] == "MISSED_BY_B":
            verb = "did not move in B (cleared in A)" if (oc_mask & b["comp"]).any() else "did not change in B (changed in A)"
        else:
            verb = "did not move in B (cleared in A; shifted start)" if (oc_mask & b["comp"]).any() else "ended in a different state/pose in B"
        items.append(dict(
            kind="OBJECT DIFF",
            a=[int(ia0), int(ia1)], b=[int(jb0), int(jb1)],
            step=st0, end_step=st1, peak_step=st1,
            score=round(min(1.0, b["peak"]), 2), thr=OBJ_SEED_THR,
            box=b["box"], frames=max(1, st1 - st0 + 1), info=False,
            detail=f"object {idx} {verb} (from B {t_b / fps:.1f} s, {b['n_cells']} fine cells)",
        ))
    return (items, ctx) if return_context else items


def _boxes_overlap(b1, b2, iou_thr=0.08, margin=0.05):
    if b1 is None or b2 is None:
        return False
    ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter > 0.0:
        a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
        a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
        if inter / max(a1 + a2 - inter, 1e-6) >= iou_thr:
            return True
    c1x, c1y = (b1[0] + b1[2]) * 0.5, (b1[1] + b1[3]) * 0.5
    c2x, c2y = (b2[0] + b2[2]) * 0.5, (b2[1] + b2[3]) * 0.5
    in2 = (b2[0] - margin <= c1x <= b2[2] + margin) and (b2[1] - margin <= c1y <= b2[3] + margin)
    in1 = (b1[0] - margin <= c2x <= b1[2] + margin) and (b1[1] - margin <= c2y <= b1[3] + margin)
    return in1 or in2


def merge_channel_items(spatial_items, obj_items=None, arm_items=None, fps=10):
    """Merge REST DIFF (`spatial_items`), OBJECT DIFF (`obj_items`), and ARM DIFF (`arm_items`) without duplicates.

    - Each `OBJECT DIFF` upgrades/replaces ALL overlapping 16x16 `END DIFF` fragments at the same spot
      (inheriting the earliest onset time from the replaced `END DIFF`s when frames were not decoded).
    - Each `ARM DIFF` is appended unless an `END DIFF`/`MID-RUN DIFF`/`OBJECT DIFF` already covers the same
      spot and time window.
    """
    out = [dict(it) for it in (spatial_items or [])]
    if obj_items:
        drop_idx = set()
        merged_objs = []
        for obj in obj_items:
            if obj.get("info"):
                merged_objs.append(dict(obj))
                continue
            cand = dict(obj)
            hits = [i for i, prev in enumerate(out)
                    if prev["kind"] == "END DIFF" and _boxes_overlap(cand.get("box"), prev.get("box"))]
            if hits:
                # Inherit earliest onset from replaced END DIFF(s) when object onset wasn't earlier
                earliest = min(hits, key=lambda i: out[i].get("step", cand["step"]))
                if out[earliest].get("step", cand["step"]) < cand["step"]:
                    cand["a"] = [out[earliest]["a"][0], cand["a"][1]]
                    cand["b"] = [out[earliest]["b"][0], cand["b"][1]]
                    cand["step"] = out[earliest]["step"]
                    cand["frames"] = max(1, cand["end_step"] - cand["step"] + 1)
                drop_idx.update(hits)
            merged_objs.append(cand)
        out = [it for i, it in enumerate(out) if i not in drop_idx] + merged_objs
    if arm_items:
        for arm in arm_items:
            if arm.get("info") or arm.get("stuck_end"):
                out.append(dict(arm))
                continue
            ab0, ab1 = arm["b"][0] / fps, arm["b"][1] / fps
            dup = any(
                prev["kind"] in ("END DIFF", "MID-RUN DIFF", "OBJECT DIFF")
                and _boxes_overlap(arm.get("box"), prev.get("box"))
                and ab0 <= prev["b"][1] / fps + 2.5 and ab1 >= prev["b"][0] / fps - 2.5
                for prev in out
            )
            if not dup:
                out.append(dict(arm))
    return out
