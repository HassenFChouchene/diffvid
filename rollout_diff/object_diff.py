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


def _sharp_plates(frames, rob=None, mask_model=None):
    """Build crisp K=1 robot-free start_plate (earliest still uncovered pixel) and end_plate (latest
    still uncovered pixel), reusing `rob` from `robot_cover` in ~15 ms when available."""
    if rob is None:
        return build_plates(frames, use_robot_mask=True, mask_model=mask_model)
    n, h, w = frames.shape[:3]
    idx_s = np.unique(np.linspace(0, max(0, int(0.30 * (n - 1))), min(n, 5)).astype(int))
    idx_e = np.unique(np.linspace(max(0, int(0.72 * (n - 1))), n - 1, min(n, 5)).astype(int))

    def _pick(idx, latest=False):
        ms = _upsample_rob(rob[idx], h, w)
        st = _still_mask(frames, idx)
        order = list(range(len(idx) - 1, -1, -1)) if latest else list(range(len(idx)))
        plate = frames[idx[-1] if latest else idx[0]].copy()
        valid = np.zeros((h, w), dtype=bool)
        # Pass 1: robot-free AND still; Pass 2: robot-free fallback
        for ok_arr in ((~ms) & st, ~ms):
            for k in order:
                take = ok_arr[k] & (~valid)
                if take.any():
                    plate[take] = frames[idx[k]][take]
                    valid[take] = True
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


def compare_objects(fa, fb, res, mask_model=None, ra=None, rb=None, plates_tokens=None,
                    extra_goods=None, extra_goods_tokens=None):
    """Fast 32x32 robot-free object-level diff between same-scene runs A and B.

    Uses Dinomaly-style multi-layer DINOv2-reg features (layers 9 & 11 in one forward pass).
    When additional good runs are provided via `extra_goods` (list of `(frames, rob)` tuples) or
    `extra_goods_tokens` (list of `(plate_dict, F0, F1)` tuples), applies an AnomalyDINO-style patch
    memory bank (cell-wise min emergent distance across all good references) to suppress normal variation.
    Returns a list of `OBJECT DIFF` item dicts with plain-English object descriptions (no VLM).
    """
    fps = res.get("fps", 10)
    path = res.get("path") or []
    if not path:
        return []
    sa, sb = res["trim_a"][0], res["trim_b"][0]
    S = len(path)
    jb_of_step = np.array([j + sb for _, j in path], dtype=int)
    step_for_b = lambda b_f: int(np.argmin(np.abs(jb_of_step - b_f)))

    if plates_tokens is not None:
        pa, pb, Fa0, Fa1, Fb0, Fb1 = plates_tokens
    else:
        if fa is None or fb is None or len(fa) < 4 or len(fb) < 4:
            return []
        pa = _sharp_plates(fa, rob=ra, mask_model=mask_model)
        pb = _sharp_plates(fb, rob=rb, mask_model=mask_model)
        Fa0, Fa1, Fb0, Fb1 = patch_tokens_reg_layers(
            [pa["start_plate"], pa["end_plate"], pb["start_plate"], pb["end_plate"]], layers=OBJ_LAYERS
        )

    # Valid cells: both end plates uncovered by the robot (strict >= 0.72 so arm halos never leak!)
    va = cv2.resize(pa["valid_end"].astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) >= 0.72
    vb = cv2.resize(pb["valid_end"].astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) >= 0.72
    valid = va & vb
    if int(valid.sum()) < 32:
        return []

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
            vg = cv2.resize(gp["valid_end"].astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) >= 0.72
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
    else:
        d_em = np.clip(d_end - d_start, 0.0, None) * valid.astype(np.float32)

    # Suppress faint residuals right along the robot's parked end edges (keeps real objects the arm hovered over!)
    if ra is not None and rb is not None:
        rc_a = cv2.resize(ra[-min(len(ra), 8):].mean(0), (G, G), interpolation=cv2.INTER_LINEAR)
        rc_b = cv2.resize(rb[-min(len(rb), 8):].mean(0), (G, G), interpolation=cv2.INTER_LINEAR)
        near_arm = np.maximum(rc_a, rc_b) > 0.12
        d_em = np.where(near_arm & (d_em < 0.52), d_em * 0.4, d_em)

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
        elif b["role"] == "MISSED_BY_B":
            verb = "did not change in B (changed in A)"
        else:
            verb = "ended in a different state/pose in B"
        items.append(dict(
            kind="OBJECT DIFF",
            a=[int(ia0), int(ia1)], b=[int(jb0), int(jb1)],
            step=st0, end_step=st1, peak_step=st1,
            score=round(min(1.0, b["peak"]), 2), thr=OBJ_SEED_THR,
            box=b["box"], frames=max(1, st1 - st0 + 1), info=False,
            detail=f"object {idx} {verb} (from B {t_b / fps:.1f} s, {b['n_cells']} fine cells)",
        ))
    return items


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
