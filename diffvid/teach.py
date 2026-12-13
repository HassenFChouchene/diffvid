"""Teach once from good runs, then check every new run (`diffvid teach` / `diffvid check`).

No VLM, no per-task rules, no fixed object lists. Everything is learnt from good runs of the task:
  - robot-free start / end pictures of each run (Grounding DINO + SAM 2.1 robot cut-out, or --mask-model),
  - 32x32 DINOv2-reg features of those pictures,
  - zones: places that receive things in most good runs (empty-looking alike at the start, varied at the end),
  - the normal end state: good-run end features around every cell,
  - thresholds from leave-one-out over the good runs (no good run is flagged by the others).

A check reports task-agnostic end-state claims, each with the evidence it rests on:
  UNEXPECTED    something looks unexpected at the end outside the task regions
  INCOMPLETE    a task region changed much less from start to end than in every good run
  WRONG TARGET  what ended up in one task region looks like what good runs leave in another
  WRONG STATE   a spot inside a task region looks unlike every good run's end
  WRONG LAYOUT  a task region's overall end arrangement is unlike every good run's
"""
import base64
import functools
import json
from pathlib import Path

import cv2
import numpy as np

from . import report as R
from .core import load_run
from .object_diff import OBJ_LAYERS, _pair_diff_32, _sharp_plates
from .world.config import G
from .world.match import _box3_smooth
from .world.models import patch_tokens_reg_layers

# Let the usual side-by-side video report (report.write_html) draw and grade check claims too.
R.COLORS.update({"UNEXPECTED": "#dc2626", "INCOMPLETE": "#ea580c", "WRONG TARGET": "#c026d3", "WRONG STATE": "#0891b2",
                 "WRONG SPOT": "#7c3aed", "SPOT EMPTY": "#a16207", "WRONG LAYOUT": "#0e7490", "VANISHED": "#be123c",
                 "ALREADY DONE": "#d97706", "CAMERA MOVED": "#9333ea", "TIMEOUT": "#b91c1c",
                 "MISSED STEP": "#c2410c", "KNOWN FAILURE": "#be123c"})
R.FAILS.update({"UNEXPECTED", "INCOMPLETE", "WRONG TARGET", "WRONG STATE", "WRONG SPOT", "SPOT EMPTY", "WRONG LAYOUT",
                "VANISHED", "CAMERA MOVED", "TIMEOUT", "MISSED STEP", "KNOWN FAILURE"})

WIN = 2              # +-2 cells (about +-6 % of the frame) of position tolerance against good runs
CHANGE_THR = 0.35    # start-vs-end distance (same run) that counts as "something changed here"
ZONE_SHARE = 0.6     # a zone receives things in at least 60 % of good runs
MIN_CELLS = 4        # smallest claim: 4 of 32x32 cells
LEFT_FLOOR = 0.30    # UNEXPECTED never fires below this end-state distance, however quiet the good runs were
LEFT_MARGIN = 0.05   # ... and needs this much more than the worst good run at that place (leave-one-out)
SHORT_FRAC = 0.5     # a region fill below half of the smallest good-run fill -> INCOMPLETE
SMALL_CELLS = 2      # a thin or small thing on the unsmoothed map: at least 2 patches over its own leave-one-out bar
OBJ_THR = 0.5        # a placed thing: cells whose start-vs-end distance is at least this (stronger than CHANGE_THR)
WRONG_MARGIN = 0.02  # WRONG TARGET needs this much more than the worst good-run item (leave-one-out)
SUBZONES = False     # (off: no measured gain) keep separate landing spots separate (knife, fork, plate, glass) instead of merging them
IN_ZONE = True       # also judge each zone's end look against the good runs (wrong pose or state in the right place)
SPOTS = False        # (off: +14 false claims, 1/22 good runs flagged) inside a zone: things put where no good run puts anything / a place every good run fills left empty
ZONE_LOOK = True     # the whole zone's end arrangement (4x4 layout fingerprint) vs every good run's
VANISH = False       # (off: +15 false claims, 7/22 good runs flagged) something left its place and arrived nowhere
SPOT_TOL = 1         # one cell of slack for places inside a zone (finer than WIN: placement inside a zone is precise)
DEPTH = False        # (off: flagged 16/22 good runs) Depth Anything V2 Small (Apache-2.0) on the start/end pictures as a second channel
DEPTH_MULT = 1.1     # depth bar = worst held-out good run x 1.1 (the convention calibrate uses for timing)
LAYOUT_STRONG = 1.45 # strong 4x4 spatial rearrangement ratio that triggers WRONG LAYOUT on its own
CONTENT_STRONG = 1.45 # strong order-invariant (k=1) content shift ratio that triggers WRONG LAYOUT on its own
LAYOUT_FLOOR = 0.035 # minimum 4x4 cosine bar (prevents 97%+ identical rigid placements firing WRONG LAYOUT)
CONTENT_FLOOR = 0.065 # minimum 1x1 cosine bar (prevents 93.5%+ identical content under tiny camera tilt firing WRONG LAYOUT)
ZONE_VIS_MIN = 0.65  # minimum unoccluded share of a region required before flagging INCOMPLETE
SELF_BG = True       # within-frame self-background check under cross-session lighting shifts (off when lighting matches)
SELF_BG_K = 8        # distant static background anchors used per cell
SELF_BG_STORE = 24   # candidate anchors stored (sorted best-first) so arm-occluded anchors fall back cleanly
SELF_BG_DIST = 4     # minimum grid distance (cells) from a cell to its background anchors
SELF_BG_LUMA = 15.0  # minimum static-background luminance shift (LAB L) to activate cross-session self-bg
SELF_BG_MAT = 24.0   # max teach material distance (chroma + texture + mild L) to treat a cell as background-like
SELF_BG_CHK = 32.0   # max same-frame full LAB+texture distance to confirm a cell matches this run's own background
SELF_BG_FLAT = 12.0  # max local std_L and edge gradient for flat background surfaces (excludes textured/3D objects)
TASK_OBJ_SIM = 0.65  # min DINOv2 component-mean cosine to demo moved task-object patches for unchanged spots
TASK_OBJ_MAX = 256   # max task-object patch descriptors stored in .teach model
AUTO_ALIGN = True    # auto-correct small fixed-camera vibration/tilt via ECC on static background
ALIGN_MAX_SHIFT = 0.12   # max correctable shift as fraction of frame size (~12%)
ALIGN_MAX_DEG = 6.0      # max correctable camera rotation (degrees); above -> CAMERA MOVED
REGION_ZOOM = True       # auto zoomed 32x32 DINOv2 check on localized workspace for thin/small parts
ZOOM_MAX_AREA = 0.72     # only zoom when workspace box covers <=72% of frame (meaningful resolution gain)
ZOOM_WIN = 1             # +-1 zoomed cell tolerance (finer than coarse WIN=2)
ZOOM_FLOOR = 0.48        # minimum zoomed end-state cosine distance floor (prevents minor shadow/edge false alarms)
ZOOM_MARGIN = 0.08       # leave-one-out margin above worst held-out good run
ZOOM_MIN_CELLS = 5       # default zoomed min cells (auto-calibrated down to 2-4 via Start-as-End pseudo-failures when task objects are small)


# ---------------------------------------------------------------- auto ECC camera-drift alignment
def _ecc_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Zero-mean normalized cross-correlation (same objective as OpenCV ECC) over masked pixels."""
    if mask is not None and mask.any():
        va, vb = a[mask].astype(np.float64), b[mask].astype(np.float64)
    else:
        va, vb = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    if len(va) < 50:
        return 0.0
    va = va - va.mean()
    vb = vb - vb.mean()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-8 else 0.0


def estimate_camera_drift(ref_rgb: np.ndarray, cur_rgb: np.ndarray, static_mask_g: np.ndarray | None = None) -> dict:
    """Estimate Euclidean camera drift (dx, dy, angle) from `cur_rgb` back to `ref_rgb` using ECC
    on static background pixels. Fast (~15 ms CPU) and safe (never warps if already aligned)."""
    h, w = cur_rgb.shape[:2]
    if ref_rgb is None or float(np.std(cur_rgb)) < 5.0 or float(np.std(ref_rgb)) < 5.0:
        return dict(status="OK", dx=0.0, dy=0.0, deg=0.0, cc0=1.0, cc1=1.0, M=None)

    aw = min(320, w)
    ah = max(32, int(round(h * (aw / float(w)))))
    sx, sy = w / float(aw), h / float(ah)

    ref_g = cv2.cvtColor(cv2.resize(ref_rgb, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
    cur_g = cv2.cvtColor(cv2.resize(cur_rgb, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)

    mask_u8 = None
    mask_bool = None
    if static_mask_g is not None:
        m = cv2.resize(static_mask_g.astype(np.uint8), (aw, ah), interpolation=cv2.INTER_NEAREST) > 0
        if float(m.mean()) >= 0.20:
            mask_bool = m
            mask_u8 = (m.astype(np.uint8) * 255)

    cc0 = _ecc_corr(ref_g, cur_g, mask_bool)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
    try:
        # findTransformECC maps template (ref_g) -> input (cur_g); WARP_INVERSE_MAP aligns cur_g -> ref_g
        cc1, warp = cv2.findTransformECC(ref_g, cur_g, warp, cv2.MOTION_EUCLIDEAN, criteria, mask_u8, 3)
        cc1 = float(cc1)
    except cv2.error:
        cc1 = cc0
        warp = np.eye(2, 3, dtype=np.float32)

    # Convert warp (cur -> ref via WARP_INVERSE_MAP) to explicit forward cur -> ref affine matrix
    M_inv = cv2.invertAffineTransform(warp)
    deg = float(np.degrees(np.arctan2(M_inv[1, 0], M_inv[0, 0])))
    dx_s, dy_s = float(M_inv[0, 2]), float(M_inv[1, 2])
    dx_px, dy_px = dx_s * sx, dy_s * sy
    shift_frac = float(np.hypot(dx_px / max(w, 1), dy_px / max(h, 1)))

    # Scale affine matrix to full native (w, h) coordinates
    S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    S_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M3 = np.vstack([M_inv.astype(np.float64), [0.0, 0.0, 1.0]])
    M_full = (S @ M3 @ S_inv)[:2, :].astype(np.float32)

    # Check if camera moved beyond safe auto-correction range (never fire if unwarped background already correlates >= 0.80)
    if cc0 < 0.80 and (shift_frac > ALIGN_MAX_SHIFT or abs(deg) > ALIGN_MAX_DEG) and cc1 >= cc0:
        return dict(status="CAMERA_MOVED", dx=round(dx_px, 1), dy=round(dy_px, 1), deg=round(deg, 2),
                    shift_frac=round(shift_frac, 4), cc0=round(cc0, 3), cc1=round(cc1, 3), M=None)

    # If ECC failed completely and raw correlation is very low, check coarse rotation/shift failure
    if cc0 < 0.45 and cc1 < 0.55:
        return dict(status="CAMERA_MOVED", dx=round(dx_px, 1), dy=round(dy_px, 1), deg=round(deg, 2),
                    shift_frac=round(shift_frac, 4), cc0=round(cc0, 3), cc1=round(cc1, 3), M=None)

    # Small negligible jitter: leave untouched to avoid any interpolation blur
    if shift_frac < 0.004 and abs(deg) < 0.25:
        return dict(status="OK", dx=round(dx_px, 1), dy=round(dy_px, 1), deg=round(deg, 2),
                    shift_frac=round(shift_frac, 4), cc0=round(cc0, 3), cc1=round(cc1, 3), M=None)

    # Correctable drift: require real ECC improvement so we never warp on lighting/object changes
    if cc1 >= 0.70 and cc1 > cc0 + 0.015:
        return dict(status="CORRECTED", dx=round(dx_px, 1), dy=round(dy_px, 1), deg=round(deg, 2),
                    shift_frac=round(shift_frac, 4), cc0=round(cc0, 3), cc1=round(cc1, 3), M=M_full)

    return dict(status="OK", dx=round(dx_px, 1), dy=round(dy_px, 1), deg=round(deg, 2),
                shift_frac=round(shift_frac, 4), cc0=round(cc0, 3), cc1=round(cc1, 3), M=None)


def _zoom_boxes_from_mask(changed: np.ndarray, zones: np.ndarray, workspace: np.ndarray) -> list[list[float]]:
    """Return 1-2 tight normalized crop boxes [x0,y0,x1,y1] covering active object zones at 2-4x zoom."""
    # When the task has 2 compact learned task regions (e.g. two sorting bowls/dishes), zoom tightly onto each region
    if zones is not None and len(zones) == 2:
        z_crops = []
        for zm in zones:
            if not np.any(zm):
                continue
            zb = _box(zm)
            pad_z = 0.03
            c = [max(0.0, round(zb[0] - pad_z, 4)), max(0.0, round(zb[1] - pad_z, 4)),
                 min(1.0, round(zb[2] + pad_z, 4)), min(1.0, round(zb[3] + pad_z, 4))]
            if 0.01 < (c[2] - c[0]) * (c[3] - c[1]) <= 0.35:
                z_crops.append(c)
        if len(z_crops) == 2:
            return z_crops
    if changed is not None and len(changed):
        ch_any = (changed.sum(0) >= 2) if len(changed) >= 4 else changed.any(0)
        if not ch_any.any():
            ch_any = changed.any(0)
    else:
        ch_any = np.zeros((G, G), bool)
    z_any = np.any(zones, axis=0) if (zones is not None and len(zones)) else np.zeros((G, G), bool)
    base = ch_any | z_any
    if not base.any():
        base = workspace
    if not base.any():
        return []
    # Try single tight box first if compact enough for genuine zoom gain (<= 55% of frame)
    b = _box(base)
    pad = 0.08
    single = [max(0.0, round(b[0] - pad, 4)), max(0.0, round(b[1] - pad, 4)),
              min(1.0, round(b[2] + pad, 4)), min(1.0, round(b[3] + pad, 4))]
    if 0.01 < (single[2] - single[0]) * (single[3] - single[1]) <= 0.55:
        return [single]
    # Otherwise cluster into up to 2 compact sub-regions (e.g. pick zone + place zone)
    merged = cv2.dilate(base.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    comps = sorted(_components(merged, min_cells=4), key=lambda m: -int(m.sum()))[:2]
    boxes = []
    for comp in comps:
        cb = _box(comp & base if (comp & base).any() else comp)
        zb = [max(0.0, round(cb[0] - pad, 4)), max(0.0, round(cb[1] - pad, 4)),
              min(1.0, round(cb[2] + pad, 4)), min(1.0, round(cb[3] + pad, 4))]
        if 0.01 < (zb[2] - zb[0]) * (zb[3] - zb[1]) <= ZOOM_MAX_AREA:
            boxes.append(zb)
    # Fallback: if still too wide (single giant cluster), zoom into left + right halves of `single`
    if not boxes:
        mx = round(0.5 * (single[0] + single[2]), 4)
        for x0, x1 in ((single[0], min(1.0, mx + 0.04)), (max(0.0, mx - 0.04), single[2])):
            zb = [x0, single[1], x1, single[3]]
            if 0.01 < (zb[2] - zb[0]) * (zb[3] - zb[1]) <= ZOOM_MAX_AREA:
                boxes.append(zb)
    return boxes[:2]


def _zoom_crops_feats(img_rgb: np.ndarray, valid_g: np.ndarray, zboxes: list[list[float]]):
    """Extract batched (K, G, G, D) DINOv2 features + (K, G, G) valid masks for K zoomed crops."""
    h, w = img_rgb.shape[:2]
    vg_full = cv2.resize(valid_g.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    crops, vcs = [], []
    for zbox in zboxes:
        x0 = max(0, min(w - 8, int(round(zbox[0] * w))))
        y0 = max(0, min(h - 8, int(round(zbox[1] * h))))
        x1 = max(x0 + 8, min(w, int(round(zbox[2] * w))))
        y1 = max(y0 + 8, min(h, int(round(zbox[3] * h))))
        crops.append(img_rgb[y0:y1, x0:x1])
        vcs.append(_grid(vg_full[y0:y1, x0:x1], G))
    Fs = patch_tokens_reg_layers(crops, layers=OBJ_LAYERS)
    return [_fuse(F) for F in Fs], vcs


def _learn_arm_end(states: list[dict]) -> dict:
    """Self-calibrating end-of-episode arm-retraction check (leave-one-out).
    Activates only when all good demos consistently park/retract their arm into the same home zone
    (LOO extra arm area <= 4% of frame); automatically disables itself on tasks with random end arm poses."""
    if len(states) < 2 or any(s.get("arm_end") is None for s in states):
        return {}
    k3 = np.ones((3, 3), np.uint8)
    aes = [cv2.resize(np.asarray(s["arm_end"], np.float32), (G, G), interpolation=cv2.INTER_AREA) >= 0.25 for s in states]
    n = len(aes)
    loo_extras = []
    for r in range(n):
        other = np.zeros((G, G), bool)
        for k in range(n):
            if k != r:
                other |= aes[k]
        other_dil = cv2.dilate(other.astype(np.uint8), k3) > 0
        loo_extras.append(float((aes[r] & (~other_dil)).mean()))
    loo_max = max(loo_extras)
    if loo_max > 0.04:
        return {}
    union_all = np.zeros((G, G), bool)
    for m in aes:
        union_all |= m
    union_dil = cv2.dilate(union_all.astype(np.uint8), k3) > 0
    bar = max(0.020, loo_max * 2.0 + 0.012)
    return dict(arm_end_union=union_dil, arm_end_bar=np.array(bar, dtype=np.float32))


def _check_arm_end(model: dict, s: dict) -> list[dict]:
    """Flag INCOMPLETE when the robot arm ends extended outside the learnt good-run home pose."""
    if "arm_end_union" not in model or "arm_end_bar" not in model or s.get("arm_end") is None:
        return []
    ae_g = cv2.resize(np.asarray(s["arm_end"], np.float32), (G, G), interpolation=cv2.INTER_AREA) >= 0.25
    extra = ae_g & (~model["arm_end_union"].astype(bool))
    frac = float(extra.mean())
    bar = float(model["arm_end_bar"])
    if frac <= bar or not extra.any():
        return []
    comps = _components(extra, min_cells=8)
    big = max(comps, key=lambda m: int(m.sum())) if comps else extra
    box = _box(big)
    return [dict(
        kind="INCOMPLETE",
        box=box,
        score=round(frac / max(bar, 1e-6), 3),
        since="end",
        text=f"robot arm did not retract ({where(box)}): still extended over the workspace at the end, unlike all {model['meta']['n_runs']} good runs",
        evidence=f"{frac * 100:.1f}% arm area outside good-run home pose (bar {bar * 100:.1f}%)",
    )]


def _learn_region_zoom(states: list[dict], changed: np.ndarray, zones: np.ndarray, workspace: np.ndarray) -> dict:
    """Learn high-resolution zoomed 32x32 DINOv2 end-state banks over 1-2 tight active object crops.
    Self-calibrates (min_cells, floor, margin) per crop using each demo's own start_img as a Start-as-End
    pseudo-failure: stays conservative (5 cells, 0.48 floor) on large objects, and automatically tightens
    down to 2-4 cells / lower floor only when the task's actual unpicked object is small or low-contrast."""
    if not REGION_ZOOM or len(states) < 2 or any(s.get("end_img") is None for s in states):
        return {}
    if float(np.std(states[0]["end_img"])) < 5.0:
        return {}
    zboxes = _zoom_boxes_from_mask(changed, zones, workspace)
    if not zboxes:
        return {}
    n, k_z = len(states), len(zboxes)
    all_zf, all_zv = [[] for _ in range(k_z)], [[] for _ in range(k_z)]
    has_start = all(s.get("start_img") is not None and s.get("valid_s") is not None for s in states)
    all_zsf, all_zsv = ([[] for _ in range(k_z)], [[] for _ in range(k_z)]) if has_start else (None, None)
    for s in states:
        fs, vs = _zoom_crops_feats(s["end_img"], s["valid_e"], zboxes)
        for ci in range(k_z):
            all_zf[ci].append(fs[ci])
            all_zv[ci].append(vs[ci])
        if has_start:
            sfs, svs = _zoom_crops_feats(s["start_img"], s["valid_s"], zboxes)
            for ci in range(k_z):
                all_zsf[ci].append(sfs[ci])
                all_zsv[ci].append(svs[ci])

    k3 = np.ones((3, 3), np.uint8)
    # Ordered from most conservative to most sensitive: only tighten if Start-as-End proves this task's object needs it
    cand_cfgs = [(5, ZOOM_FLOOR), (4, ZOOM_FLOOR), (3, ZOOM_FLOOR), (2, ZOOM_FLOOR), (3, 0.42), (2, 0.42)]
    kept_boxes, kept_zf, kept_zv, kept_thr, kept_mc = [], [], [], [], []
    kept_zc, kept_zc_bar = [], []
    ones_g = np.ones((G, G), bool)
    for ci in range(k_z):
        ZF, ZV = all_zf[ci], all_zv[ci]
        # Zoomed order-invariant (k=1) content bank for tight per-region crops (catches wrong-size/wrong-type items inside bowls)
        z_cont = np.stack([zone_layout(ZF[r], ZV[r], ones_g, k=1) for r in range(n)])
        sc1 = z_cont @ z_cont.T
        zc_loo = max(1.0 - float(np.delete(sc1[r], r).max()) for r in range(n))
        # Activate zoomed content bar only on compact learned-zone crops (e.g. sorting bowls) with real demo variation
        zb_area = (zboxes[ci][2] - zboxes[ci][0]) * (zboxes[ci][3] - zboxes[ci][1])
        has_zones = zones is not None and len(zones) >= 1
        zc_bar = max(0.048, zc_loo * 1.35) if (has_zones and n >= 3 and zb_area <= 0.35 and 0.005 < zc_loo <= 0.08) else 9.0
        loo_list = []
        for r in range(n):
            sim = window_max_sim(ZF[r], [ZF[k] for k in range(n) if k != r],
                                 [ZV[k] for k in range(n) if k != r], win=ZOOM_WIN)
            loo_list.append(np.where(ZV[r] & (sim > -0.5), np.clip(1.0 - sim, 0.0, 1.0), 0.0))
        loo = np.stack(loo_list)
        loo_max_dil = cv2.dilate(loo.max(0), k3)
        loo_others_dil = [cv2.dilate(np.delete(loo, r, 0).max(0), k3) for r in range(n)]

        sfail = None
        if has_start:
            ZSF, ZSV = all_zsf[ci], all_zsv[ci]
            sf_list = []
            for r in range(n):
                sim = window_max_sim(ZSF[r], [ZF[k] for k in range(n) if k != r],
                                     [ZV[k] for k in range(n) if k != r], win=ZOOM_WIN)
                sf_list.append(np.where(ZSV[r] & (sim > -0.5), np.clip(1.0 - sim, 0.0, 1.0), 0.0))
            sfail = np.stack(sf_list)

        def _min_safe_margin(mc, fl):
            for m in np.arange(ZOOM_MARGIN, 1.0, 0.02):
                fp = False
                for r in range(n):
                    bar_r = np.maximum(loo_others_dil[r] + m, fl)
                    if _components((loo[r] > bar_r) & ZV[r], min_cells=mc):
                        fp = True
                        break
                if not fp:
                    return float(m)
            return None

        best_cfg = None
        best_caught = -1
        for mc, fl in cand_cfgs:
            mz = _min_safe_margin(mc, fl)
            if mz is None:
                continue
            bar = np.maximum(loo_max_dil + mz, fl).astype(np.float32)
            if sfail is None:
                best_cfg = (mc, bar)
                break
            caught = sum(1 for r in range(n) if _components((sfail[r] > bar) & ZSV[r], min_cells=mc))
            if best_cfg is None or caught > best_caught:
                best_caught = caught
                best_cfg = (mc, bar)
            if caught == n:
                break

        if best_cfg is not None:
            mc_sel, bar_sel = best_cfg
            kept_boxes.append(zboxes[ci])
            kept_zf.append(np.stack(ZF).astype(np.float16))
            kept_zv.append(np.stack(ZV))
            kept_thr.append(bar_sel)
            kept_mc.append(int(mc_sel))
            kept_zc.append(z_cont.astype(np.float16))
            kept_zc_bar.append(float(zc_bar))
    if not kept_boxes:
        return {}
    return dict(
        zoom_boxes=np.array(kept_boxes, np.float32),     # (K, 4)
        Z_bank=np.stack(kept_zf, axis=0),                # (K, n, G, G, D)
        Zv_bank=np.stack(kept_zv, axis=0),               # (K, n, G, G)
        zoom_thr=np.stack(kept_thr, axis=0),             # (K, G, G)
        zoom_min_cells=np.array(kept_mc, np.int32),      # (K,) self-calibrated per crop
        zoom_content=np.stack(kept_zc, axis=0),          # (K, n, D) zoomed k=1 content descriptors
        zoom_content_bar=np.array(kept_zc_bar, np.float32),
    )


def _learn_contrastive(states: list[dict], bad_states: list[dict], workspace: np.ndarray, zones: list) -> dict:
    """Learn up to 3 LOO-verified contrastive detectors from known failure runs (`--bad`).

    For each bad run, locates the spatial spot where it departs most from all good runs, extracts
    zoomed 32x32 DINOv2-reg features (when RGB plates are available), and fits a 1D good-vs-bad
    linear direction `w` strictly verified by leave-one-out on the good runs (0 LOO false alarms).
    """
    if not bad_states or len(states) < 2:
        return {}
    n = len(states)
    E_bank, Ve_bank = [s["E"] for s in states], [s["valid_e"] for s in states]
    loo_maps = []
    for r in range(n):
        others = [k for k in range(n) if k != r]
        d = 1.0 - window_max_sim(E_bank[r], [E_bank[k] for k in others], [Ve_bank[k] for k in others])
        loo_maps.append(np.where(Ve_bank[r], d, 0.0))
    loo_max_map = np.stack(loo_maps).max(0)

    use_zoom = (all(s.get("end_img") is not None for s in states)
                and all(s.get("end_img") is not None for s in bad_states)
                and float(np.std(states[0]["end_img"])) >= 5.0)

    # Propose a focused crop box per bad run centered on its peak contrastive excess
    cand_boxes = []
    for bi, bs in enumerate(bad_states):
        bd = 1.0 - window_max_sim(bs["E"], E_bank, Ve_bank)
        valid_ws = bs["valid_e"].astype(bool) & workspace.astype(bool)
        excess = np.where(valid_ws, bd - loo_max_map, 0.0)
        if float(excess.max()) > 0.02:
            py, px = np.unravel_index(int(np.argmax(excess)), excess.shape)
            # Tight box around peak (~30% of frame)
            half = max(4, G // 6)
            y0, y1 = max(0, py - half), min(G, py + half + 1)
            x0, x1 = max(0, px - half), min(G, px + half + 1)
            cbox = [round(x0 / G, 4), round(y0 / G, 4), round(x1 / G, 4), round(y1 / G, 4)]
        elif len(zones):
            cbox = _box(np.any(zones, axis=0))
        elif workspace.any():
            cbox = _box(workspace)
        else:
            cbox = [0.0, 0.0, 1.0, 1.0]
        # Deduplicate overlapping boxes (IoU > 0.5) by grouping their bad indices
        merged = False
        for entry in cand_boxes:
            eb = entry[0]
            ix0, iy0 = max(eb[0], cbox[0]), max(eb[1], cbox[1])
            ix1, iy1 = min(eb[2], cbox[2]), min(eb[3], cbox[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            ua = (eb[2] - eb[0]) * (eb[3] - eb[1]) + (cbox[2] - cbox[0]) * (cbox[3] - cbox[1]) - inter
            if ua > 0 and inter / ua > 0.5:
                entry[1].append(bi)
                merged = True
                break
        if not merged:
            cand_boxes.append((cbox, [bi]))
    cand_boxes = cand_boxes[:3]

    kept_boxes, kept_w, kept_mask, kept_thr, kept_gmin, kept_bsc, kept_zoom = [], [], [], [], [], [], []
    for cbox, bad_idxs in cand_boxes:
        if use_zoom:
            GF, GV = [], []
            for s in states:
                fs, vs = _zoom_crops_feats(s["end_img"], s["valid_e"], [cbox])
                GF.append(fs[0])
                GV.append(vs[0])
            BF, BV = [], []
            for bi in bad_idxs:
                fs, vs = _zoom_crops_feats(bad_states[bi]["end_img"], bad_states[bi]["valid_e"], [cbox])
                BF.append(fs[0])
                BV.append(vs[0])
            GF, GV = np.stack(GF), np.stack(GV)
            BF, BV = np.stack(BF), np.stack(BV)
            gh, gw = G, G
        else:
            x0, y0 = int(cbox[0] * G), int(cbox[1] * G)
            x1, y1 = max(x0 + 2, int(np.ceil(cbox[2] * G))), max(y0 + 2, int(np.ceil(cbox[3] * G)))
            GF = np.stack([s["E"][y0:y1, x0:x1] for s in states])
            GV = np.stack([s["valid_e"][y0:y1, x0:x1] for s in states])
            BF = np.stack([bad_states[bi]["E"][y0:y1, x0:x1] for bi in bad_idxs])
            BV = np.stack([bad_states[bi]["valid_e"][y0:y1, x0:x1] for bi in bad_idxs])
            gh, gw = y1 - y0, x1 - x0

        # Identify discriminative cells inside the crop where bad departs most from good mean
        v_common = (GV.mean(0) >= 0.5) & (BV.mean(0) >= 0.5)
        if int(v_common.sum()) < 4:
            continue
        g_mean = GF.mean(0).astype(np.float32)
        g_mean /= np.maximum(np.linalg.norm(g_mean, axis=-1, keepdims=True), 1e-8)
        g_var = (1.0 - (GF * g_mean[None]).sum(-1)).max(0)
        b_diff = (1.0 - (BF * g_mean[None]).sum(-1)).mean(0)
        score_map = np.where(v_common, b_diff - g_var, -1e9)
        flat_vals = score_map[v_common]
        k_top = max(4, min(int(0.20 * len(flat_vals)), 64))
        thr_cell = float(np.partition(flat_vals, -k_top)[-k_top])
        fmask = v_common & (score_map >= thr_cell)
        if int(fmask.sum()) < 4:
            continue

        def _pool_mask(F_arr, V_arr):
            out_u = []
            for i in range(len(F_arr)):
                m = fmask & V_arr[i]
                v = F_arr[i][m].mean(0) if m.any() else F_arr[i][fmask].mean(0)
                v = v.astype(np.float32)
                v /= max(float(np.linalg.norm(v)), 1e-8)
                out_u.append(v)
            return np.stack(out_u, axis=0)

        u_g = _pool_mask(GF, GV)                                    # (N, D)
        u_b = _pool_mask(BF, BV)                                    # (K_b, D)
        u_b_mean = u_b.mean(0)
        u_b_mean /= max(float(np.linalg.norm(u_b_mean)), 1e-8)

        # Strict Leave-One-Out verification on good runs
        s_good_loo = []
        for r in range(n):
            ug_other = np.delete(u_g, r, axis=0).mean(0)
            ug_other /= max(float(np.linalg.norm(ug_other)), 1e-8)
            w_r = ug_other - u_b_mean
            wn = float(np.linalg.norm(w_r))
            if wn < 1e-6:
                s_good_loo.append(-1.0)
                continue
            w_r /= wn
            s_good_loo.append(float(np.dot(u_g[r], w_r)))

        ug_all = u_g.mean(0)
        ug_all /= max(float(np.linalg.norm(ug_all)), 1e-8)
        w_full = ug_all - u_b_mean
        wn = float(np.linalg.norm(w_full))
        if wn < 1e-6:
            continue
        w_full /= wn
        s_bad_max = float((u_b @ w_full).max())
        s_good_min = float(min(s_good_loo))

        if s_good_min <= s_bad_max + 0.08 or s_bad_max >= -0.05:    # not cleanly separable LOO -> skip
            continue
        gap = s_good_min - s_bad_max
        # Require test runs to sit genuinely on the BAD side of the good/bad midpoint (0.0)
        thr = min(-0.02, s_good_min - 0.60 * gap)

        # Store mask in a fixed (G, G) array for clean stacking
        mask_g = np.zeros((G, G), dtype=bool)
        if use_zoom:
            mask_g = fmask
        else:
            x0, y0 = int(cbox[0] * G), int(cbox[1] * G)
            mask_g[y0:y0 + gh, x0:x0 + gw] = fmask
        kept_boxes.append(cbox)
        kept_w.append(w_full.astype(np.float32))
        kept_mask.append(mask_g)
        kept_thr.append(float(thr))
        kept_gmin.append(s_good_min)
        kept_bsc.append(s_bad_max)
        kept_zoom.append(bool(use_zoom))

    if not kept_boxes:
        return {}
    return dict(
        contra_boxes=np.array(kept_boxes, dtype=np.float32),
        contra_w=np.stack(kept_w, axis=0).astype(np.float32),
        contra_mask=np.stack(kept_mask, axis=0),
        contra_thr=np.array(kept_thr, dtype=np.float32),
        contra_good_min=np.array(kept_gmin, dtype=np.float32),
        contra_bad_sc=np.array(kept_bsc, dtype=np.float32),
        contra_zoomed=np.array(kept_zoom, dtype=bool),
    )


def _check_contrastive(model: dict, s: dict, claims: list[dict]) -> list[dict]:
    """Run contrastive good-vs-bad detectors learned from `--bad` failure examples."""
    if "contra_boxes" not in model or len(model["contra_boxes"]) == 0:
        return []
    boxes = model["contra_boxes"].astype(np.float32)
    ws = model["contra_w"].astype(np.float32)
    masks = model["contra_mask"].astype(bool)
    thrs = model["contra_thr"].astype(np.float32)
    gmins = model["contra_good_min"].astype(np.float32)
    bscs = model["contra_bad_sc"].astype(np.float32)
    zoomed = model["contra_zoomed"].astype(bool)
    out = []
    for i in range(len(boxes)):
        cbox = [float(x) for x in boxes[i]]
        # Don't duplicate if an existing visual failure already flagged this exact spot
        if any(c.get("box") and _touch(c["box"], cbox, m=0.02) and c["kind"] in ("UNEXPECTED", "INCOMPLETE", "WRONG STATE", "WRONG TARGET") for c in claims):
            continue
        if zoomed[i] and s.get("end_img") is not None:
            fs, vs = _zoom_crops_feats(s["end_img"], s["valid_e"], [cbox])
            F_c, V_c = fs[0], vs[0]
            fmask = masks[i]
        else:
            F_c, V_c = s["E"], s["valid_e"].astype(bool)
            fmask = masks[i]
        m = fmask & V_c
        if int(m.sum()) < 2:
            continue
        u = F_c[m].mean(0).astype(np.float32)
        u /= max(float(np.linalg.norm(u)), 1e-8)
        sc = float(np.dot(u, ws[i]))
        if sc < float(thrs[i]):
            out.append(dict(
                kind="KNOWN FAILURE",
                box=cbox,
                score=round(float(thrs[i]) - sc, 3),
                since="end",
                text=f"matches a taught failure pattern ({where(cbox)}) at the end",
                evidence=f"good-vs-bad score {sc:.3f} < bar {float(thrs[i]):.3f} (good runs >= {float(gmins[i]):.3f}, taught fail {float(bscs[i]):.3f})",
            ))
    return out


def _check_region_zoom(model: dict, s: dict, claims: list[dict], zones: np.ndarray, ignore_distractors: bool = False) -> list[dict]:
    """Run zoomed 32x32 DINOv2 check on 1-2 active object crops to catch thin/small objects missed on coarse grid."""
    if not REGION_ZOOM or "Z_bank" not in model or "zoom_boxes" not in model or s.get("end_img") is None:
        return []
    zboxes = [list(map(float, b)) for b in model["zoom_boxes"]]
    zfs, zvs = _zoom_crops_feats(s["end_img"], s["valid_e"], zboxes)
    zsfs = _zoom_crops_feats(s["start_img"], s["valid_s"], zboxes)[0] if (ignore_distractors and s.get("start_img") is not None) else None
    z_mcs = model.get("zoom_min_cells")

    out = []
    zone_any = np.any(zones, axis=0) if len(zones) else np.zeros((G, G), bool)
    for ci, zbox in enumerate(zboxes):
        Z_bank = list(model["Z_bank"][ci].astype(np.float32))
        Zv_bank = list(model["Zv_bank"][ci].astype(bool))
        z_thr = model["zoom_thr"][ci].astype(np.float32)
        mc = int(z_mcs[ci]) if (z_mcs is not None and ci < len(z_mcs)) else ZOOM_MIN_CELLS
        zf, zv = zfs[ci], zvs[ci]
        sim = window_max_sim(zf, Z_bank, Zv_bank, win=ZOOM_WIN)
        dist = np.where(zv & (sim > -0.5), np.clip(1.0 - sim, 0.0, 1.0), 0.0)
        z_ch = np.clip(1.0 - (zsfs[ci] * zf).sum(-1), 0.0, 2.0) if zsfs is not None else None
        hits = (dist > z_thr) & zv
        zw, zh = zbox[2] - zbox[0], zbox[3] - zbox[1]
        for comp in _components(hits, min_cells=mc):
            cb = _box(comp)
            fb = [
                round(zbox[0] + cb[0] * zw, 4),
                round(zbox[1] + cb[1] * zh, 4),
                round(zbox[0] + cb[2] * zw, 4),
                round(zbox[1] + cb[3] * zh, 4),
            ]
            if any(c.get("box") and _touch(c["box"], fb, m=0.02) for c in claims + out):
                continue
            cx, cy = int(min(G - 1, max(0, (fb[0] + fb[2]) * 0.5 * G))), int(min(G - 1, max(0, (fb[1] + fb[3]) * 0.5 * G)))
            kind = "WRONG STATE" if zone_any[cy, cx] else "UNEXPECTED"
            if ignore_distractors and kind == "UNEXPECTED" and z_ch is not None:
                if float(z_ch[comp].max()) < CHANGE_THR:
                    continue
            peak = float(dist[comp].max())
            bar = float(z_thr[comp].mean())
            out.append(dict(
                kind=kind,
                box=fb,
                score=round(peak / max(bar, 1e-6), 3),
                text=f"{colour(s['end_img'], fb)} small/thin object here ({where(fb)}) at the end; differs from all {model['meta']['n_runs']} good runs (zoomed check)",
                evidence=f"zoomed look {peak:.2f} vs bar {bar:.2f} ({int(comp.sum())} zoomed cells)",
            ))
        if not any(c.get("box") and _touch(c["box"], zbox, m=0.0) for c in claims + out):
            if "zoom_content" in model and "zoom_content_bar" in model and ci < len(model["zoom_content_bar"]):
                zc_bar = float(model["zoom_content_bar"][ci])
                if zc_bar < 1.0 and float(zv.mean()) >= 0.70:
                    zc_cur = zone_layout(zf, zv, np.ones((G, G), bool), k=1)
                    zc_bank = model["zoom_content"][ci].astype(np.float32)
                    zc_d = 1.0 - float((zc_bank @ zc_cur).max())
                    if zc_d > zc_bar:
                        out.append(dict(
                            kind="WRONG STATE",
                            box=zbox,
                            score=round(zc_d / max(zc_bar, 1e-6), 3),
                            since="end",
                            text=f"contents in {where(zbox)} differ from all {model['meta']['n_runs']} good runs (zoomed content check)",
                            evidence=f"zoomed content dist {zc_d:.3f} > bar {zc_bar:.3f} ({zc_d / max(zc_bar, 1e-6):.2f}x)",
                        ))
    return out


def _align_plates_to_model(model: dict, pl: dict, cover: np.ndarray, arm_end: np.ndarray):
    """Apply Auto ECC camera-drift alignment against the taught model's static background reference."""
    ref_rgb = model.get("align_ref")
    if ref_rgb is None:
        ref_rgb = model.get("preview")
    if ref_rgb is None:
        return pl, cover, arm_end, None, dict(status="OK", dx=0.0, dy=0.0, deg=0.0, cc0=1.0, cc1=1.0, M=None)

    zones = model.get("zones")
    static_g = ~np.any(zones.astype(bool), axis=0) if (zones is not None and len(zones)) else None
    drift = estimate_camera_drift(ref_rgb, pl["start_plate"], static_mask_g=static_g)
    if drift["status"] != "CORRECTED" or drift["M"] is None:
        return pl, cover, arm_end, None, drift

    M = drift["M"]
    h, w = pl["start_plate"].shape[:2]
    sp = cv2.warpAffine(pl["start_plate"], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ep = cv2.warpAffine(pl["end_plate"], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    vs = cv2.warpAffine(pl["valid_start"].astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    ve = cv2.warpAffine(pl["valid_end"].astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    fov = cv2.warpAffine(np.ones((h, w), np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0

    ch, cw = cover.shape[:2]
    if (ch, cw) != (h, w):
        cover_full = cv2.resize(cover.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        cover_full = cover.astype(np.float32)
    cover_w = cv2.warpAffine(cover_full, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if arm_end is not None:
        ah, aw = arm_end.shape[:2]
        ae_full = cv2.resize(arm_end.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) if (ah, aw) != (h, w) else arm_end.astype(np.uint8)
        arm_end_w = cv2.warpAffine(ae_full, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    else:
        arm_end_w = None

    pl_out = dict(pl, start_plate=sp, end_plate=ep, valid_start=vs & fov, valid_end=ve & fov)
    return pl_out, cover_w, arm_end_w, _grid(fov), drift


# ---------------------------------------------------------------- one run -> robot-free state
def _grid(mask, g=G):
    return cv2.resize(mask.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA) >= 0.72


def _fuse(F):
    """(L, G, G, D) multi-layer tokens -> (G, G, D) unit vectors."""
    v = F.mean(0) if F.ndim == 4 else F
    return (v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)).astype(np.float32)


FINE_WIDTH = 768     # full-resolution pictures for small things: native size, at most twice the normal width (memory)


def _load_fine(spec, fps, cam):
    from .core import episode_frames, video_frames
    if "#" in str(spec):
        root, ep = str(spec).rsplit("#", 1)
        return episode_frames(int(ep), fps, size=None, root=root, cam=cam, width=FINE_WIDTH)
    w = int(cv2.VideoCapture(str(spec)).get(cv2.CAP_PROP_FRAME_WIDTH)) or FINE_WIDTH
    return video_frames(spec, fps, size=None, width=min(w, FINE_WIDTH))


def _fine_features(start, end):
    """Two full-resolution pictures -> (G2, G2, D) features each (G2 = 2 G): DINOv2 on 2 x 2 tiles, stitched."""
    def tiles(im):
        h, w = im.shape[:2]
        return [im[:h // 2, :w // 2], im[:h // 2, w // 2:], im[h // 2:, :w // 2], im[h // 2:, w // 2:]]
    T = patch_tokens_reg_layers(tiles(start) + tiles(end), layers=OBJ_LAYERS)
    stitch = lambda t: np.concatenate([np.concatenate([t[0], t[1]], axis=-2), np.concatenate([t[2], t[3]], axis=-2)], axis=-3)
    return _fuse(stitch(T[:4])), _fuse(stitch(T[4:]))


@functools.lru_cache(maxsize=1)
def _depth_model():
    from transformers import DepthAnythingForDepthEstimation     # USE_TF=0 is set by .world.models
    from .world.models import quiet_model_load, select_device
    name = "depth-anything/Depth-Anything-V2-Small-hf"           # Apache-2.0 (Base/Large are non-commercial)
    dev = select_device()
    with quiet_model_load():
        try:
            m = DepthAnythingForDepthEstimation.from_pretrained(name, local_files_only=True)
        except ImportError:
            raise
        except Exception:
            print("downloading Depth Anything V2 Small (first run only; cached afterwards) ...", flush=True)
            m = DepthAnythingForDepthEstimation.from_pretrained(name)
    m = m.to(dev).eval()
    return m.half() if dev == "cuda" else m


def depth_maps(imgs):
    """RGB pictures -> (G, G) relative depth per picture, normalised by its own median and spread, so runs of the
    same fixed camera can be compared cell by cell."""
    import torch
    m = _depth_model()
    dev, dt = next(m.parameters()).device, next(m.parameters()).dtype
    x = np.stack([cv2.resize(im, (518, 392), interpolation=cv2.INTER_AREA) for im in imgs]).astype(np.float32) / 255
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    with torch.no_grad():
        d = m(pixel_values=torch.as_tensor(x).permute(0, 3, 1, 2).to(dev, dt)).predicted_depth.float().cpu().numpy()
    out = []
    for di in d:
        g = cv2.resize(di, (G, G), interpolation=cv2.INTER_AREA)
        med = float(np.median(g))
        out.append(((g - med) / (1.4826 * float(np.median(np.abs(g - med))) + 1e-6)).astype(np.float32))
    return out


def window_min_absdiff(D, bank, bank_valid, win=WIN):
    """Per cell, the smallest |depth difference| to any valid bank cell within +-win cells."""
    best = np.full(D.shape, np.inf, np.float32)
    gh, gw = D.shape
    for X, V in zip(bank, bank_valid):
        for dy in range(-win, win + 1):
            for dx in range(-win, win + 1):
                ya0, ya1, yb0, yb1 = max(0, -dy), gh - max(0, dy), max(0, dy), gh - max(0, -dy)
                xa0, xa1, xb0, xb1 = max(0, -dx), gw - max(0, dx), max(0, dx), gw - max(0, -dx)
                diff = np.where(V[yb0:yb1, xb0:xb1], np.abs(D[ya0:ya1, xa0:xa1] - X[yb0:yb1, xb0:xb1]), np.inf)
                np.minimum(best[ya0:ya1, xa0:xa1], diff, out=best[ya0:ya1, xa0:xa1])
    return np.where(np.isfinite(best), best, 0.0).astype(np.float32)


def run_state(run, fps=10, cam="side", mask_model=None, log=None, fine=False, spec=None, align_model=None):
    """A video / LeRobot episode (or its frames) -> robot-free start and end pictures plus 32x32 features."""
    frames = load_run(run, fps=fps, cam=cam) if isinstance(run, (str, Path)) else run
    if mask_model is None:
        from .robot_mask import estimate_robot_cover
        rob, kf = estimate_robot_cover(frames, log=log, return_keyframes=True)
        pl = _sharp_plates(frames, rob=rob, kf_masks=kf)
        cover = np.asarray(rob, np.float32).max(0)                  # where the arm was at any time (16x16)
        kf_idx, kf_m = kf
        arm_end = (kf_m[-1].astype(bool)
                   if len(kf_m) and int(kf_idx[-1]) == len(frames) - 1 and float(kf_m[-1].mean()) < 0.90
                   else cv2.resize(np.asarray(rob[-1], np.float32), frames.shape[2:0:-1], interpolation=cv2.INTER_LINEAR) >= 0.2)
    else:
        from .world.plates import _frame_motion_envelope, _sample_indices
        idx = _sample_indices(len(frames))
        if len(idx) == 0 or int(idx[-1]) != len(frames) - 1:
            idx = np.append(idx, len(frames) - 1).astype(int)
        env = _frame_motion_envelope(frames)
        ms = np.asarray(mask_model(frames, idx, env), dtype=bool)
        pl = _sharp_plates(frames, kf_masks=(idx, ms))
        cover = ms.any(0).astype(np.float32)
        arm_end = ms[-1]
    fov_g, drift = None, None
    if AUTO_ALIGN and align_model is not None:
        pl, cover, arm_end, fov_g, drift = _align_plates_to_model(align_model, pl, cover, arm_end)
    reach = cv2.resize(cover, (G, G), interpolation=cv2.INTER_AREA) >= 0.2
    F0, F1 = patch_tokens_reg_layers([pl["start_plate"], pl["end_plate"]], layers=OBJ_LAYERS)
    out = dict(S=_fuse(F0), E=_fuse(F1), valid_s=_grid(pl["valid_start"]), valid_e=_grid(pl["valid_end"]),
               change=_pair_diff_32(None, None, F0, F1, rad=1), start_img=pl["start_plate"],
               end_img=pl["end_plate"], reach=reach, n=len(frames), arm_end=arm_end)
    if fov_g is not None:
        out["fov_g"] = fov_g
    if drift is not None:
        out["drift"] = drift
    if DEPTH:
        out["D_s"], out["D_e"] = depth_maps([pl["start_plate"], pl["end_plate"]])
    spec = spec or (run if isinstance(run, (str, Path)) else None)
    if fine and spec is not None:            # same robot cut-out, applied to full-resolution frames
        ff = _load_fine(spec, fps, cam)
        if mask_model is None:
            kf_idx, kf_m = kf
            up = [cv2.resize(np.asarray(m, np.uint8), (ff.shape[2], ff.shape[1]), interpolation=cv2.INTER_NEAREST) > 0
                  for m in kf_m]
            pf = _sharp_plates(ff, rob=rob, kf_masks=(kf_idx, up))
        else:
            pf = _sharp_plates(ff, mask_model=mask_model)
        g2 = 2 * G
        out.update(zip(("S_fine", "E_fine"), _fine_features(pf["start_plate"], pf["end_plate"])))
        out.update(valid_s_fine=_grid(pf["valid_start"], g2), valid_e_fine=_grid(pf["valid_end"], g2),
                   end_img_fine=pf["end_plate"])
    return out


# ---------------------------------------------------------------- shared maths
def window_max_sim(F, bank, bank_valid, win=WIN):
    """Per cell, the best cosine similarity of F[y, x] to any valid bank feature within +-win cells."""
    if len(bank) == 0:
        return np.full(F.shape[:2], -1.0, np.float32)
    gh, gw = F.shape[:2]
    try:
        import torch
        if torch.cuda.is_available() and len(bank) >= 1:
            dev = torch.device("cuda")
            ft = torch.as_tensor(F, device=dev, dtype=torch.float16)
            xb = torch.as_tensor(np.asarray(bank, dtype=np.float16), device=dev)          # (N, H, W, D)
            vb = torch.as_tensor(np.asarray(bank_valid, dtype=bool), device=dev)         # (N, H, W)
            best = torch.full((gh, gw), -1.0, device=dev, dtype=torch.float32)
            for dy in range(-win, win + 1):
                ya0, ya1, yb0, yb1 = max(0, -dy), gh - max(0, dy), max(0, dy), gh - max(0, -dy)
                for dx in range(-win, win + 1):
                    xa0, xa1, xb0, xb1 = max(0, -dx), gw - max(0, dx), max(0, dx), gw - max(0, -dx)
                    sim = (ft[ya0:ya1, xa0:xa1].unsqueeze(0) * xb[:, yb0:yb1, xb0:xb1]).sum(-1).float()
                    sim = torch.where(vb[:, yb0:yb1, xb0:xb1], sim, -1.0)
                    best[ya0:ya1, xa0:xa1] = torch.maximum(best[ya0:ya1, xa0:xa1], sim.max(0).values)
            return best.cpu().numpy()
    except Exception:
        pass
    best = np.full((gh, gw), -1.0, np.float32)
    for X, V in zip(bank, bank_valid):
        X = X.astype(np.float32)
        for dy in range(-win, win + 1):
            for dx in range(-win, win + 1):
                ya0, ya1, yb0, yb1 = max(0, -dy), gh - max(0, dy), max(0, dy), gh - max(0, -dy)
                xa0, xa1, xb0, xb1 = max(0, -dx), gw - max(0, dx), max(0, dx), gw - max(0, -dx)
                sim = (F[ya0:ya1, xa0:xa1] * X[yb0:yb1, xb0:xb1]).sum(-1)
                sim = np.where(V[yb0:yb1, xb0:xb1], sim, -1.0)
                np.maximum(best[ya0:ya1, xa0:xa1], sim, out=best[ya0:ya1, xa0:xa1])
    return best


def _spread(feats):
    """Mean pairwise cosine distance across runs, per cell: how much a place varies between good runs."""
    n, acc = len(feats), np.zeros((G, G), np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            acc += 1.0 - (feats[i] * feats[j]).sum(-1)
    return acc / max(1, n * (n - 1) // 2)


def _components(mask, min_cells=MIN_CELLS):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [lab == k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_cells]


def zone_layout(E, valid, zm, k=4):
    """A zone's end arrangement: its box split into k x k blocks, mean feature per block (zone and robot-free cells
    only), concatenated and normalised. Things lying elsewhere or in another pose change the layout, not just a spot."""
    ys, xs = np.nonzero(zm)
    sub, m = E[ys.min():ys.max() + 1, xs.min():xs.max() + 1], (zm & valid)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    parts = []
    for rows in np.array_split(np.arange(sub.shape[0]), k):
        for cols in np.array_split(np.arange(sub.shape[1]), k):
            blk, mk = sub[np.ix_(rows, cols)], m[np.ix_(rows, cols)]
            parts.append(blk[mk].mean(0) if mk.any() else np.zeros(E.shape[-1], np.float32))
    v = np.concatenate(parts)
    return (v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32)


def _residual(A, B):
    """What is in A but not in B, per cell: A minus its part along B, normalised."""
    r = A - (A * B).sum(-1, keepdims=True) * B
    return r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6)


def departures_and_matches(s, d_end, d_start, bar, outside, arrive):
    """Things that left their place in this run: changed, clear at the end like good runs (d_end <= bar) and occupied
    at the start (d_start > bar), outside the zones. For each, how well its look matches anything that arrived
    (best cosine between what left and what came, cell by cell). Returns [(component, best match)]."""
    changed = _changed(s)
    left = _residual(s["S"], s["E"])                            # what was there at the start
    came = _residual(s["E"], s["S"])[changed & arrive]         # what is new at the end, where things arrive
    out = []
    for comp in _components(changed & outside & (d_end <= bar) & (d_start > bar)):
        v = left[comp].mean(0)
        v = v / max(float(np.linalg.norm(v)), 1e-6)
        out.append((comp, float((came @ v).max()) if len(came) else -1.0))
    return out


def _grow_apart(comps, steps):
    """Grow each component by `steps` cells (8-neighbour), a cell going to whichever reaches it first: no merging."""
    lab = np.zeros((G, G), np.int32)
    for k, c in enumerate(comps, 1):
        lab[c] = k
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(steps):
        free = lab == 0
        for k in range(1, len(comps) + 1):
            grow = (cv2.dilate((lab == k).astype(np.uint8), k3) > 0) & free & (lab == 0)
            lab[grow] = k
    return [lab == k for k in range(1, len(comps) + 1)]


def _box(mask):
    ys, xs = np.nonzero(mask)
    gh, gw = mask.shape
    return [round(xs.min() / gw, 4), round(ys.min() / gh, 4), round((xs.max() + 1) / gw, 4), round((ys.max() + 1) / gh, 4)]


def where(box):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    v = "top" if cy < 0.34 else "bottom" if cy > 0.66 else ""
    h = "left" if cx < 0.34 else "right" if cx > 0.66 else ""
    return "-".join(p for p in (v, h) if p) or "middle"


def colour(img, box):
    """Plain colour word of the dominant pixels in `box` (HSV bins, no model)."""
    h, w = img.shape[:2]
    crop = img[int(box[1] * h):max(int(box[1] * h) + 1, int(box[3] * h)),
               int(box[0] * w):max(int(box[0] * w) + 1, int(box[2] * w))]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    sat = hsv[hsv[:, 1] >= 60]
    if len(sat) < 0.25 * len(hsv):
        v = float(np.median(hsv[:, 2]))
        return "dark" if v < 70 else "white" if v > 185 else "grey"
    hue = float(np.median(sat[:, 0]))
    for lim, name in ((8, "red"), (20, "orange"), (33, "yellow"), (80, "green"), (100, "cyan"), (130, "blue"),
                      (150, "purple"), (170, "pink")):
        if hue < lim:
            return name
    return "red"


# ---------------------------------------------------------------- teach
def _changed(s):
    return (s["change"] >= CHANGE_THR) & s["valid_s"] & s["valid_e"]


def _objects(s, zones):
    """Things placed in each zone: strongly changed cell groups, each described by WHAT WAS ADDED there
    (end feature minus its own start feature), so the container around it does not decide the match."""
    r = s["E"] - (s["E"] * s["S"]).sum(-1, keepdims=True) * s["S"]
    r /= np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6)
    strong = (s["change"] >= OBJ_THR) & s["valid_s"] & s["valid_e"]
    out = []
    for z, zm in enumerate(zones):
        for comp in _components(strong & zm, min_cells=3):
            v = r[comp].mean(0)
            out.append((z, comp, (v / max(float(np.linalg.norm(v)), 1e-6)).astype(np.float32)))
    return out


def _margin(v, z, descs, zone_of):
    """How much more a placed thing looks like another zone's good-run things than like its own zone's."""
    if not len(descs):
        return -2.0, z
    sims = descs @ v
    own = sims[zone_of == z].max() if (zone_of == z).any() else -1.0
    if not (zone_of != z).any():
        return -2.0, z
    k = int(np.argmax(np.where(zone_of != z, sims, -9.0)))
    return float(sims[k] - own), int(zone_of[k])


def teach(states, runs=(), task="", log=print, bad_states=None):
    """Good-run states (+ optional known failure `bad_states`) -> a taught model (dict of arrays + meta)."""
    n = len(states)
    if n < 2:
        raise ValueError("teach needs at least 2 good runs (3-5 recommended)")
    changed = np.stack([_changed(s) for s in states])
    share = changed.mean(0)
    var_s, var_e = _spread([s["S"] for s in states]), _spread([s["E"] for s in states])
    raw = (share >= ZONE_SHARE) & (var_e > var_s)                 # receives things, rather than gives them away
    if SUBZONES:                    # each landing spot grows by WIN on its own; neighbours never merge into one zone
        zones = _grow_apart(_components(raw, min_cells=2), WIN)  # (no gap closing first: that joins neighbours)
        zones = [z for z in zones if z.sum() >= MIN_CELLS]
    else:
        raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        raw = cv2.dilate(raw, np.ones((2 * WIN + 1, 2 * WIN + 1), np.uint8)) > 0   # things land a little apart each run
        zones = _components(raw)
    if not zones and changed.any():  # thin/varied-spot items inside one container: ±2-cell consensus fallback
        dil_ch = np.stack([cv2.dilate(c.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for c in changed])
        raw_dil = (dil_ch.mean(0) >= ZONE_SHARE) & (var_e > var_s)
        raw_dil &= cv2.dilate(changed.any(0).astype(np.uint8), np.ones((2 * WIN + 1, 2 * WIN + 1), np.uint8)) > 0
        if SUBZONES:
            cand_z = _grow_apart(_components(raw_dil, min_cells=2), WIN)
            cand_z = [z for z in cand_z if z.sum() >= MIN_CELLS]
        else:
            cand_z = _components(raw_dil)
        min_runs = max(2, int(np.ceil(ZONE_SHARE * n)))
        zones = [z for z in cand_z if sum(1 for r in range(n) if (changed[r] & z).any()) >= min_runs]
    zones.sort(key=lambda m: _box(m)[0])
    zone_any = np.any(zones, axis=0) if zones else np.zeros((G, G), bool)
    near_zone = cv2.dilate(zone_any.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    fills = [[int((changed[r] & zm).sum()) for r in range(n)] for zm in zones]
    # The slot map: where inside the zones good runs put things, and (leave-one-out) how large a held-out good run's
    # odd spots and empty usual places can get, so normal slot-to-slot variation is not reported.
    look, look_meta = {}, {}
    if ZONE_LOOK and zones and n >= 3:          # each zone's 4x4 spatial layout + 1x1 order-invariant content
        L = np.stack([[zone_layout(s["E"], s["valid_e"], zm, k=4) for zm in zones] for s in states])   # (n, Z, 16*D)
        L1 = np.stack([[zone_layout(s["E"], s["valid_e"], zm, k=1) for zm in zones] for s in states])  # (n, Z, D)
        bars, c_bars = [], []
        for z in range(len(zones)):
            sims = L[:, z] @ L[:, z].T
            bars.append(round(float(max(1.0 - np.max(np.delete(sims[r], r)) for r in range(n))) * DEPTH_MULT, 4))
            s1 = L1[:, z] @ L1[:, z].T
            c_bars.append(round(float(max(1.0 - np.max(np.delete(s1[r], r)) for r in range(n))) * DEPTH_MULT, 4))
        look = dict(zone_layouts=L.astype(np.float16), zone_contents=L1.astype(np.float16))
        look_meta = dict(zone_look_bar=bars, zone_content_bar=c_bars)
    spots, spot_meta = {}, {}
    if SPOTS and zones:
        zone_all = np.any(zones, axis=0)
        arr = np.stack([changed[r] & zone_all for r in range(n)])
        tk = np.ones((2 * SPOT_TOL + 1, 2 * SPOT_TOL + 1), np.uint8)
        nov, mis = [0], [0]
        for r in range(n):
            others = np.delete(arr, r, 0)
            nov += [int(c.sum()) for c in _components(arr[r] & ~(cv2.dilate(others.any(0).astype(np.uint8), tk) > 0), 1)]
            mis += [int(c.sum()) for c in _components(others.all(0) & ~(cv2.dilate(arr[r].astype(np.uint8), tk) > 0), 1)]
        spots, spot_meta = dict(arr_bank=arr), dict(spot_novel_max=max(nov), spot_missing_max=max(mis))
    # Workspace: where the arm reaches or things change in good runs. Chairs, shelves and people in the
    # background are outside it, so nothing is reported there.
    # Require consensus (>=2 runs when n>=3) and ignore saturated whole-frame reach blobs (>72% of frame)
    # so a single noisy background flicker or camera shake never blows up workspace to 100%.
    changed_ws = (changed.sum(0) >= 2) if n >= 3 else changed.any(0)
    reaches = [s.get("reach", np.zeros((G, G), bool)).astype(bool) for s in states]
    loc_reaches = [r for r in reaches if 0.01 < float(r.mean()) <= 0.72]
    if len(loc_reaches) >= 3:
        reach_ws = np.stack(loc_reaches).sum(0) >= 2
    elif loc_reaches:
        reach_ws = np.any(loc_reaches, axis=0)
    elif reaches and all(float(r.mean()) > 0.98 for r in reaches):
        reach_ws = np.ones((G, G), bool)
    else:
        reach_ws = np.zeros((G, G), bool)
    seen = changed_ws | reach_ws
    if not seen.any():
        seen = changed.any(0) | np.any(reaches, axis=0)
    k_ws = np.ones((3, 3), np.uint8) if float(seen.mean()) >= 0.25 else np.ones((2 * WIN + 1, 2 * WIN + 1), np.uint8)
    workspace = (cv2.dilate(seen.astype(np.uint8), k_ws) > 0) if seen.any() else np.ones((G, G), bool)
    objs = [(z, v, r) for r, s in enumerate(states) for z, _, v in _objects(s, zones)]
    D = states[0]["E"].shape[-1]
    obj_desc = np.stack([v for _, v, _ in objs]) if objs else np.zeros((0, D), np.float32)
    obj_zone = np.array([z for z, _, _ in objs], int)
    obj_run = np.array([r for _, _, r in objs], int)

    # Demo main-object patch bank: foreground patches of the item(s) actually picked/placed in good runs,
    # stripped of bare static background so tabletop distractors never match uncovered table patches.
    tobj_list = []
    for r, s in enumerate(states):
        cm = changed[r]
        if not cm.any():
            continue
        bg_m = (~cm) & s["valid_s"] & s["valid_e"]
        bg_vecs = s["E"][bg_m].astype(np.float32) if bg_m.any() else np.zeros((0, D), np.float32)
        if len(bg_vecs) > 256:
            bg_vecs = bg_vecs[np.linspace(0, len(bg_vecs) - 1, 256, dtype=int)]
        if len(bg_vecs):
            bg_vecs /= np.maximum(np.linalg.norm(bg_vecs, axis=-1, keepdims=True), 1e-8)

        if zone_any.any():
            src_m = cm & ~near_zone
            dst_m = cm & zone_any
            cand_parts = []
            if src_m.any():
                cand_parts.append(s["S"][src_m].astype(np.float32))
            if dst_m.any():
                cand_parts.append(s["E"][dst_m].astype(np.float32))
            cand = np.concatenate(cand_parts, axis=0) if cand_parts else np.zeros((0, D), np.float32)
        else:
            # 0-region task: keep whichever side (START or END) is further from the static background
            sv = s["S"][cm].astype(np.float32)
            ev = s["E"][cm].astype(np.float32)
            if len(bg_vecs):
                sn = sv / np.maximum(np.linalg.norm(sv, axis=-1, keepdims=True), 1e-8)
                en = ev / np.maximum(np.linalg.norm(ev, axis=-1, keepdims=True), 1e-8)
                sim_s = (sn @ bg_vecs.T).max(axis=1)
                sim_e = (en @ bg_vecs.T).max(axis=1)
                cand = np.where((sim_s <= sim_e)[:, None], sv, ev)
            else:
                cand = np.concatenate([sv, ev], axis=0)

        if len(cand):
            cn = cand / np.maximum(np.linalg.norm(cand, axis=-1, keepdims=True), 1e-8)
            if len(bg_vecs):
                fg = (cn @ bg_vecs.T).max(axis=1) < 0.78
                if fg.any():
                    cand = cand[fg]
            tobj_list.append(cand)
    if tobj_list:
        tb = np.concatenate(tobj_list, axis=0).astype(np.float32)
        if len(tb) > TASK_OBJ_MAX:
            tb = tb[np.linspace(0, len(tb) - 1, TASK_OBJ_MAX, dtype=int)]
        tb /= np.maximum(np.linalg.norm(tb, axis=-1, keepdims=True), 1e-8)
        task_obj_bank = tb.astype(np.float16)
    else:
        task_obj_bank = np.zeros((0, D), np.float16)

    # Leave-one-out: how far each good run's end state is from the other good runs, per place.
    E_bank, Ve_bank = [s["E"] for s in states], [s["valid_e"] for s in states]
    loo, loo_raw = np.zeros((n, G, G), np.float32), np.zeros((n, G, G), np.float32)
    for r in range(n):
        others = [k for k in range(n) if k != r]
        d = 1.0 - window_max_sim(E_bank[r], [E_bank[k] for k in others], [Ve_bank[k] for k in others])
        loo[r] = np.where(Ve_bank[r], _box3_smooth(d, Ve_bank[r])[0], 0.0)
        loo_raw[r] = np.where(Ve_bank[r], d, 0.0)
    k3 = np.ones((3, 3), np.uint8)
    k_left = np.ones((2 * WIN + 1, 2 * WIN + 1), np.uint8)
    left_thr = np.maximum(cv2.dilate(loo.max(0), k_left) + LEFT_MARGIN, LEFT_FLOOR).astype(np.float32)
    # VANISHED bar: in good runs everything that leaves its place arrives somewhere; the worst such match.
    van_meta = {}
    if VANISH and zones:
        arrive = np.ones((G, G), bool)                         # what arrived: anywhere newly occupied
        matches = []
        for r in range(n):
            others = [k for k in range(n) if k != r]
            d0 = 1.0 - window_max_sim(states[r]["S"], [E_bank[k] for k in others], [Ve_bank[k] for k in others])
            d0 = np.where(states[r]["valid_s"], _box3_smooth(d0, states[r]["valid_s"])[0], 0.0)
            matches += [m for _, m in departures_and_matches(states[r], loo[r], d0, left_thr, ~near_zone & workspace,
                                                              arrive)]
        if matches:
            van_meta = dict(vanish_bar=round(min(matches), 4), n_departures=len(matches))
    # Same idea on the unsmoothed map (thin or small things the smoothing erases), but that map is noisier, so its
    # margin is learnt: the smallest margin at which no good run, held out, shows a single small spot against the
    # bar built from the other good runs.
    def _spots(m):
        for r in range(n):
            bar = np.maximum(cv2.dilate(np.delete(loo_raw, r, 0).max(0), k3) + m, LEFT_FLOOR)
            if _components((loo_raw[r] > bar) & Ve_bank[r] & ~near_zone, min_cells=SMALL_CELLS):
                return True
        return False
    small_margin = next((m for m in np.arange(LEFT_MARGIN, 1.0, 0.01) if not _spots(m)), None)
    left_thr_raw = (np.maximum(cv2.dilate(loo_raw.max(0), k3) + small_margin, LEFT_FLOOR).astype(np.float32)
                    if small_margin is not None and n >= 3 else np.full((G, G), 9.0, np.float32))   # 9 = path off
    fine = {}
    if n >= 3 and all("E_fine" in s for s in states):           # full-resolution 64x64 grid for small things
        Ef, Vf = [s["E_fine"] for s in states], [s["valid_e_fine"] for s in states]
        g2 = Ef[0].shape[0]
        wf = WIN * g2 // G                                      # same tolerance in real distance
        up = lambda m: cv2.resize(m.astype(np.uint8), (g2, g2), interpolation=cv2.INTER_NEAREST) > 0
        near_f, ws_f = up(near_zone), up(workspace)
        loo_f = np.stack([np.where(Vf[r], 1.0 - window_max_sim(Ef[r], [Ef[k] for k in range(n) if k != r],
                                                               [Vf[k] for k in range(n) if k != r], win=wf), 0.0)
                          for r in range(n)])

        def _spots_f(m):
            for r in range(n):
                bar = np.maximum(cv2.dilate(np.delete(loo_f, r, 0).max(0), k3) + m, LEFT_FLOOR)
                if _components((loo_f[r] > bar) & Vf[r] & ~near_f & ws_f, min_cells=SMALL_CELLS):
                    return True
            return False
        mf = next((m for m in np.arange(LEFT_MARGIN, 1.0, 0.01) if not _spots_f(m)), None)
        if mf is not None:
            fine = dict(E_fine_bank=np.stack(Ef).astype(np.float16), Ve_fine_bank=np.stack(Vf),
                        left_thr_fine=np.maximum(cv2.dilate(loo_f.max(0), k3) + mf, LEFT_FLOOR).astype(np.float32))

    depth = {}
    if DEPTH and all("D_e" in s for s in states):
        DE = [s["D_e"] for s in states]
        dl = np.zeros((n, G, G), np.float32)
        for r in range(n):
            dd = window_min_absdiff(DE[r], [DE[k] for k in range(n) if k != r], [Ve_bank[k] for k in range(n) if k != r])
            dl[r] = np.where(Ve_bank[r], _box3_smooth(dd, Ve_bank[r])[0], 0.0)
        depth = dict(D_bank=np.stack(DE).astype(np.float32),
                     depth_thr=np.maximum(cv2.dilate(dl.max(0), k3) * DEPTH_MULT, 1e-3).astype(np.float32))

    # WRONG ZONE bar: no good-run object may look more like another zone than the other good runs allow,
    # and a claim can only fire when the item actually looks closer to another zone than its own (margin >= WRONG_MARGIN).
    loo_m = [_margin(v, z, obj_desc[obj_run != r], obj_zone[obj_run != r])[0] for z, v, r in objs]
    wrong_thr = max(max(loo_m) + WRONG_MARGIN, WRONG_MARGIN) if len(zones) > 1 and loo_m else None

    meta = dict(version=1, task=task, runs=[str(x) for x in runs], n_runs=n, grid=G,
                zones=[dict(id=z + 1, box=_box(zm), where=where(_box(zm)), fills=fills[z],
                            receives_in=int((changed[:, zm].any(1)).sum())) for z, zm in enumerate(zones)],
                wrong_thr=None if wrong_thr is None else round(float(wrong_thr), 3), n_objects=len(objs), **spot_meta, **look_meta, **van_meta,
                left_thr_median=round(float(np.median(left_thr[~near_zone])) if (~near_zone).any() else LEFT_FLOOR, 3),
                params=dict(WIN=WIN, CHANGE_THR=CHANGE_THR, ZONE_SHARE=ZONE_SHARE, MIN_CELLS=MIN_CELLS,
                            LEFT_FLOOR=LEFT_FLOOR, LEFT_MARGIN=LEFT_MARGIN, SHORT_FRAC=SHORT_FRAC,
                            OBJ_THR=OBJ_THR, WRONG_MARGIN=WRONG_MARGIN))
    if log:
        if meta["zones"]:
            log(f"taught from {n} good runs: {len(zones)} region(s) "
                + ", ".join(f"region {z['id']} ({z['where']}) receives in {z['receives_in']}/{n} runs, fill {min(z['fills'])}-{max(z['fills'])} cells"
                            for z in meta["zones"]))
        else:
            log(f"taught from {n} good runs: 0 fixed end-state region(s) "
                "(normal when objects return to their start spot or end in varying places; "
                "check still watches for unexpected leftovers and timing shifts; add --objects to track moved items)")
    self_bg = _learn_self_bg(states, zones, changed)
    zoom = _learn_region_zoom(states, changed, zones, workspace)
    arm_end_cfg = _learn_arm_end(states)
    contra = _learn_contrastive(states, bad_states or [], workspace, zones)
    if contra:
        meta["n_contrastive"] = int(len(contra["contra_thr"]))
        if log:
            log(f"contrastive teaching: learned {len(contra['contra_thr'])} failure detector(s) from {len(bad_states)} bad run(s) (0 LOO false alarms)")
    align_ref = (np.median(np.stack([s["start_img"] for s in states]), axis=0).astype(np.uint8)
                 if all(s.get("start_img") is not None for s in states) else states[0]["end_img"])
    end_imgs = (np.stack([s["end_img"] for s in states], axis=0).astype(np.uint8)
                if all(s.get("end_img") is not None and s["end_img"].shape == states[0]["end_img"].shape for s in states) else None)
    extra_imgs = dict(end_imgs=end_imgs) if end_imgs is not None else {}
    return dict(meta=meta, E_bank=np.stack(E_bank).astype(np.float16), Ve_bank=np.stack(Ve_bank),
                zones=np.stack(zones) if zones else np.zeros((0, G, G), bool), obj_desc=obj_desc.astype(np.float16),
                obj_zone=obj_zone, task_obj_bank=task_obj_bank, left_thr=left_thr, left_thr_raw=left_thr_raw, workspace=workspace, S_small=np.stack([_pool(s["S"]) for s in states]).astype(np.float16),
                preview=states[0]["end_img"], align_ref=align_ref, **extra_imgs, **fine, **depth, **spots, **look, **self_bg, **zoom, **arm_end_cfg, **contra)


def _fit_contra_on_feats(GF, GV, BF, BV, cbox, is_zoomed):
    """Fit a single LOO-verified good-vs-bad direction on `(N, h, w, D)` good & `(K, h, w, D)` bad features."""
    n = len(GF)
    if n < 2 or len(BF) < 1:
        return None
    v_common = (GV.mean(0) >= 0.5) & (BV.mean(0) >= 0.5)
    if int(v_common.sum()) < 4:
        return None
    g_mean = GF.mean(0).astype(np.float32)
    g_mean /= np.maximum(np.linalg.norm(g_mean, axis=-1, keepdims=True), 1e-8)
    g_var = (1.0 - (GF * g_mean[None]).sum(-1)).max(0)
    b_diff = (1.0 - (BF * g_mean[None]).sum(-1)).mean(0)
    score_map = np.where(v_common, b_diff - g_var, -1e9)
    flat_vals = score_map[v_common]
    k_top = max(4, min(int(0.20 * len(flat_vals)), 64))
    thr_cell = float(np.partition(flat_vals, -k_top)[-k_top])
    fmask = v_common & (score_map >= thr_cell)
    if int(fmask.sum()) < 4:
        return None

    def _pool_m(F_arr, V_arr):
        out_u = []
        for i in range(len(F_arr)):
            m = fmask & V_arr[i]
            v = F_arr[i][m].mean(0) if m.any() else F_arr[i][fmask].mean(0)
            v = v.astype(np.float32)
            v /= max(float(np.linalg.norm(v)), 1e-8)
            out_u.append(v)
        return np.stack(out_u, axis=0)

    u_g = _pool_m(GF, GV)
    u_b = _pool_m(BF, BV)
    u_b_mean = u_b.mean(0)
    u_b_mean /= max(float(np.linalg.norm(u_b_mean)), 1e-8)

    s_good_loo = []
    for r in range(n):
        ug_other = np.delete(u_g, r, axis=0).mean(0)
        ug_other /= max(float(np.linalg.norm(ug_other)), 1e-8)
        w_r = ug_other - u_b_mean
        wn = float(np.linalg.norm(w_r))
        if wn < 1e-6:
            s_good_loo.append(-1.0)
            continue
        w_r /= wn
        s_good_loo.append(float(np.dot(u_g[r], w_r)))

    ug_all = u_g.mean(0)
    ug_all /= max(float(np.linalg.norm(ug_all)), 1e-8)
    w_full = ug_all - u_b_mean
    wn = float(np.linalg.norm(w_full))
    if wn < 1e-6:
        return None
    w_full /= wn
    s_bad_max = float((u_b @ w_full).max())
    s_good_min = float(min(s_good_loo))
    if s_good_min <= s_bad_max + 0.08 or s_bad_max >= -0.05:
        return None
    gap = s_good_min - s_bad_max
    thr = min(-0.02, s_good_min - 0.60 * gap)
    return dict(box=cbox, w=w_full.astype(np.float32), mask=fmask, thr=float(thr),
                good_min=s_good_min, bad_sc=s_bad_max, zoomed=bool(is_zoomed))


def update_model(model: dict, add_good: list[dict] = (), add_bad: list[dict] = (),
                 add_good_runs: list[str] = (), log=print) -> dict:
    """Incrementally update an existing `.teach` model with new good runs (`--add-good`) and/or
    new known failure runs (`--add-bad`) without needing the original training videos."""
    m = dict(model)
    meta = json.loads(json.dumps(model["meta"]))
    m["meta"] = meta
    zones = list(m["zones"].astype(bool)) if len(m.get("zones", ())) else []
    zone_any = np.any(zones, axis=0) if zones else np.zeros((G, G), bool)
    near_zone = (cv2.dilate(zone_any.astype(np.uint8), np.ones((2 * WIN + 1, 2 * WIN + 1), np.uint8)) > 0
                 if zone_any.any() else np.zeros((G, G), bool))
    workspace = m["workspace"].astype(bool) if "workspace" in m else np.ones((G, G), bool)
    k3 = np.ones((3, 3), np.uint8)
    k_left = np.ones((2 * WIN + 1, 2 * WIN + 1), np.uint8)

    # 1. Incremental --add-good: expand banks and recompute exact Leave-One-Out thresholds
    if add_good:
        E_bank = list(m["E_bank"].astype(np.float32)) + [s["E"].astype(np.float32) for s in add_good]
        Ve_bank = list(m["Ve_bank"].astype(bool)) + [s["valid_e"].astype(bool) for s in add_good]
        n = len(E_bank)
        m["E_bank"] = np.stack(E_bank).astype(np.float16)
        m["Ve_bank"] = np.stack(Ve_bank)
        if "S_small" in m and all(s.get("S") is not None for s in add_good):
            m["S_small"] = np.concatenate(
                [m["S_small"], np.stack([_pool(s["S"]) for s in add_good]).astype(np.float16)], axis=0
            )

        # Recompute LOO left_thr & left_thr_raw
        loo, loo_raw = np.zeros((n, G, G), np.float32), np.zeros((n, G, G), np.float32)
        for r in range(n):
            others = [k for k in range(n) if k != r]
            d = 1.0 - window_max_sim(E_bank[r], [E_bank[k] for k in others], [Ve_bank[k] for k in others])
            loo[r] = np.where(Ve_bank[r], _box3_smooth(d, Ve_bank[r])[0], 0.0)
            loo_raw[r] = np.where(Ve_bank[r], d, 0.0)
        m["left_thr"] = np.maximum(cv2.dilate(loo.max(0), k_left) + LEFT_MARGIN, LEFT_FLOOR).astype(np.float32)
        if n >= 3:
            def _spots_u(mg):
                for r in range(n):
                    bar = np.maximum(cv2.dilate(np.delete(loo_raw, r, 0).max(0), k3) + mg, LEFT_FLOOR)
                    if _components((loo_raw[r] > bar) & Ve_bank[r] & ~near_zone, min_cells=SMALL_CELLS):
                        return True
                return False
            sm = next((mg for mg in np.arange(LEFT_MARGIN, 1.0, 0.01) if not _spots_u(mg)), None)
            if sm is not None:
                m["left_thr_raw"] = np.maximum(cv2.dilate(loo_raw.max(0), k3) + sm, LEFT_FLOOR).astype(np.float32)

        # Update zone fill ranges
        for s in add_good:
            ch = _changed(s)
            for z, zm in enumerate(zones):
                meta["zones"][z]["fills"].append(int((ch & zm).sum()))
                if (ch & zm).any():
                    meta["zones"][z]["receives_in"] = int(meta["zones"][z]["receives_in"]) + 1

        # Update zone_layouts / zone_contents LOO bars
        if "zone_layouts" in m and zones:
            L_new = np.stack([[zone_layout(s["E"], s["valid_e"], zm, k=4) for zm in zones] for s in add_good])
            L1_new = np.stack([[zone_layout(s["E"], s["valid_e"], zm, k=1) for zm in zones] for s in add_good])
            L = np.concatenate([m["zone_layouts"].astype(np.float32), L_new], axis=0)
            L1 = np.concatenate([m["zone_contents"].astype(np.float32), L1_new], axis=0)
            bars, c_bars = [], []
            for z in range(len(zones)):
                sims = L[:, z] @ L[:, z].T
                bars.append(round(float(max(1.0 - np.max(np.delete(sims[r], r)) for r in range(len(L)))) * DEPTH_MULT, 4))
                s1 = L1[:, z] @ L1[:, z].T
                c_bars.append(round(float(max(1.0 - np.max(np.delete(s1[r], r)) for r in range(len(L1)))) * DEPTH_MULT, 4))
            m["zone_layouts"] = L.astype(np.float16)
            m["zone_contents"] = L1.astype(np.float16)
            meta["zone_look_bar"] = bars
            meta["zone_content_bar"] = c_bars

        # Update REGION_ZOOM banks + LOO thresholds
        if "Z_bank" in m and "zoom_boxes" in m and all(s.get("end_img") is not None for s in add_good):
            zboxes = [list(map(float, b)) for b in m["zoom_boxes"]]
            k_z = len(zboxes)
            z_mcs = m.get("zoom_min_cells")
            new_zf, new_zv = [[] for _ in range(k_z)], [[] for _ in range(k_z)]
            for s in add_good:
                fs, vs = _zoom_crops_feats(s["end_img"], s["valid_e"], zboxes)
                for ci in range(k_z):
                    new_zf[ci].append(fs[ci])
                    new_zv[ci].append(vs[ci])
            upd_zf, upd_zv, upd_thr = [], [], []
            for ci in range(k_z):
                ZF = list(m["Z_bank"][ci].astype(np.float32)) + new_zf[ci]
                ZV = list(m["Zv_bank"][ci].astype(bool)) + new_zv[ci]
                mc = int(z_mcs[ci]) if (z_mcs is not None and ci < len(z_mcs)) else ZOOM_MIN_CELLS
                loo_z = np.stack([
                    np.where(ZV[r] & (sim > -0.5), np.clip(1.0 - sim, 0.0, 1.0), 0.0)
                    for r in range(len(ZF))
                    for sim in [window_max_sim(ZF[r], [ZF[k] for k in range(len(ZF)) if k != r],
                                               [ZV[k] for k in range(len(ZF)) if k != r], win=ZOOM_WIN)]
                ])
                loo_max_d = cv2.dilate(loo_z.max(0), k3)
                loo_oth = [cv2.dilate(np.delete(loo_z, r, 0).max(0), k3) for r in range(len(ZF))]
                mz = next((float(mg) for mg in np.arange(ZOOM_MARGIN, 1.0, 0.02)
                           if not any(_components((loo_z[r] > np.maximum(loo_oth[r] + mg, ZOOM_FLOOR)) & ZV[r], min_cells=mc)
                                      for r in range(len(ZF)))), ZOOM_MARGIN)
                upd_zf.append(np.stack(ZF).astype(np.float16))
                upd_zv.append(np.stack(ZV))
                upd_thr.append(np.maximum(loo_max_d + mz, ZOOM_FLOOR).astype(np.float32))
            m["Z_bank"] = np.stack(upd_zf, axis=0)
            m["Zv_bank"] = np.stack(upd_zv, axis=0)
            m["zoom_thr"] = np.stack(upd_thr, axis=0)

        # Update arm_end_union if present
        if "arm_end_union" in m:
            u_ae = m["arm_end_union"].astype(bool)
            for s in add_good:
                ae = s.get("arm_end")
                if ae is not None:
                    if ae.shape != u_ae.shape:
                        ae = cv2.resize(ae.astype(np.uint8), (u_ae.shape[1], u_ae.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    u_ae = u_ae | ae.astype(bool)
            m["arm_end_union"] = u_ae

        # Re-verify existing contrastive detectors so newly added good runs never false-alarm
        if "contra_boxes" in m and len(m["contra_boxes"]):
            keep_idx = []
            c_thrs = m["contra_thr"].astype(np.float32).copy()
            c_gmin = m["contra_good_min"].astype(np.float32).copy()
            c_bsc = m["contra_bad_sc"].astype(np.float32)
            for ci in range(len(c_thrs)):
                cbox = [float(x) for x in m["contra_boxes"][ci]]
                fmask = m["contra_mask"][ci].astype(bool)
                w_vec = m["contra_w"][ci].astype(np.float32)
                is_z = bool(m["contra_zoomed"][ci])
                min_new = float(c_gmin[ci])
                for s in add_good:
                    if is_z and s.get("end_img") is not None:
                        fs, vs = _zoom_crops_feats(s["end_img"], s["valid_e"], [cbox])
                        F_c, V_c = fs[0], vs[0]
                    else:
                        F_c, V_c = s["E"], s["valid_e"].astype(bool)
                    mk = fmask & V_c
                    if int(mk.sum()) >= 2:
                        u = F_c[mk].mean(0).astype(np.float32)
                        u /= max(float(np.linalg.norm(u)), 1e-8)
                        min_new = min(min_new, float(np.dot(u, w_vec)))
                c_gmin[ci] = min_new
                if min_new <= float(c_bsc[ci]) + 0.06:
                    continue                                        # no longer cleanly separates good from bad -> drop
                c_thrs[ci] = min(float(c_thrs[ci]), min(-0.02, min_new - 0.60 * (min_new - float(c_bsc[ci]))))
                keep_idx.append(ci)
            if keep_idx:
                for k in ("contra_boxes", "contra_w", "contra_mask", "contra_bad_sc", "contra_zoomed"):
                    m[k] = m[k][keep_idx]
                m["contra_thr"] = c_thrs[keep_idx]
                m["contra_good_min"] = c_gmin[keep_idx]
                meta["n_contrastive"] = len(keep_idx)
            else:
                for k in ("contra_boxes", "contra_w", "contra_mask", "contra_thr", "contra_good_min", "contra_bad_sc", "contra_zoomed"):
                    m.pop(k, None)
                meta.pop("n_contrastive", None)

        if "end_imgs" in m and all(s.get("end_img") is not None for s in add_good):
            ref_hw = m["end_imgs"].shape[1:3]
            app_imgs = [cv2.resize(s["end_img"], (ref_hw[1], ref_hw[0]), interpolation=cv2.INTER_AREA)
                        if s["end_img"].shape[:2] != ref_hw else s["end_img"] for s in add_good]
            m["end_imgs"] = np.concatenate([m["end_imgs"], np.stack(app_imgs, axis=0).astype(np.uint8)], axis=0)
        meta["n_runs"] = n
        meta["runs"] = list(meta.get("runs", [])) + [str(r) for r in (add_good_runs or [f"added_good_{i + 1}" for i in range(len(add_good))])]
        if log:
            log(f"updated model with +{len(add_good)} good run(s) -> {n} total good runs (LOO thresholds recalibrated)")

    # 2. Incremental --add-bad: fit LOO-verified contrastive detectors (no original videos needed!)
    if add_bad:
        E_bank = list(m["E_bank"].astype(np.float32))
        Ve_bank = list(m["Ve_bank"].astype(bool))
        n = len(E_bank)
        new_dets = []
        # Fast exact path: when compact end_imgs are stored in .teach, reuse _learn_contrastive() for full tight-crop zoom!
        if "end_imgs" in m and len(m["end_imgs"]) == n and all(bs.get("end_img") is not None for bs in add_bad):
            pseudo_good = [dict(E=E_bank[r], valid_e=Ve_bank[r], end_img=m["end_imgs"][r]) for r in range(n)]
            c_res = _learn_contrastive(pseudo_good, add_bad, workspace, zones)
            if c_res:
                for i in range(len(c_res["contra_boxes"])):
                    new_dets.append(dict(
                        box=[float(x) for x in c_res["contra_boxes"][i]],
                        w=c_res["contra_w"][i].astype(np.float32),
                        mask=c_res["contra_mask"][i].astype(bool),
                        thr=float(c_res["contra_thr"][i]),
                        good_min=float(c_res["contra_good_min"][i]),
                        bad_sc=float(c_res["contra_bad_sc"][i]),
                        zoomed=bool(c_res["contra_zoomed"][i]),
                    ))
        else:
            loo_maps = [
                np.where(Ve_bank[r], 1.0 - window_max_sim(E_bank[r], [E_bank[k] for k in range(n) if k != r],
                                                          [Ve_bank[k] for k in range(n) if k != r]), 0.0)
                for r in range(n)
            ]
            loo_max_map = np.stack(loo_maps).max(0)
            has_zoom = "Z_bank" in m and "zoom_boxes" in m and len(m["zoom_boxes"]) > 0
            zboxes = [list(map(float, b)) for b in m["zoom_boxes"]] if has_zoom else []
            for bs in add_bad:
                bd = 1.0 - window_max_sim(bs["E"], E_bank, Ve_bank)
                excess = np.where(bs["valid_e"].astype(bool) & workspace, bd - loo_max_map, 0.0)
                py, px = np.unravel_index(int(np.argmax(excess)), excess.shape)
                py_n, px_n = (py + 0.5) / G, (px + 0.5) / G
                det = None
                if has_zoom and bs.get("end_img") is not None:
                    best_ci = next((ci for ci, zb in enumerate(zboxes)
                                    if zb[0] - 0.05 <= px_n <= zb[2] + 0.05 and zb[1] - 0.05 <= py_n <= zb[3] + 0.05), None)
                    if best_ci is not None:
                        zb = zboxes[best_ci]
                        GF, GV = m["Z_bank"][best_ci].astype(np.float32), m["Zv_bank"][best_ci].astype(bool)
                        bfs, bvs = _zoom_crops_feats(bs["end_img"], bs["valid_e"], [zb])
                        det = _fit_contra_on_feats(GF, GV, np.stack([bfs[0]]), np.stack([bvs[0]]), zb, is_zoomed=True)
                if det is None:
                    half = max(4, G // 6)
                    y0, y1 = max(0, py - half), min(G, py + half + 1)
                    x0, x1 = max(0, px - half), min(G, px + half + 1)
                    cbox = [round(x0 / G, 4), round(y0 / G, 4), round(x1 / G, 4), round(y1 / G, 4)]
                    GF = np.stack([e[y0:y1, x0:x1] for e in E_bank])
                    GV = np.stack([v[y0:y1, x0:x1] for v in Ve_bank])
                    d_raw = _fit_contra_on_feats(GF, GV, np.stack([bs["E"][y0:y1, x0:x1]]),
                                                 np.stack([bs["valid_e"][y0:y1, x0:x1]]), cbox, is_zoomed=False)
                    if d_raw is not None:
                        mask_g = np.zeros((G, G), dtype=bool)
                        mask_g[y0:y1, x0:x1] = d_raw["mask"]
                        d_raw["mask"] = mask_g
                        det = d_raw
                if det is not None:
                    new_dets.append(det)

        if new_dets:
            existing = []
            if "contra_boxes" in m and len(m["contra_boxes"]):
                for i in range(len(m["contra_boxes"])):
                    existing.append(dict(
                        box=[float(x) for x in m["contra_boxes"][i]],
                        w=m["contra_w"][i].astype(np.float32),
                        mask=m["contra_mask"][i].astype(bool),
                        thr=float(m["contra_thr"][i]),
                        good_min=float(m["contra_good_min"][i]),
                        bad_sc=float(m["contra_bad_sc"][i]),
                        zoomed=bool(m["contra_zoomed"][i]),
                    ))
            all_dets = (existing + new_dets)[-6:]
            m["contra_boxes"] = np.array([d["box"] for d in all_dets], dtype=np.float32)
            m["contra_w"] = np.stack([d["w"] for d in all_dets], axis=0).astype(np.float32)
            m["contra_mask"] = np.stack([d["mask"] for d in all_dets], axis=0)
            m["contra_thr"] = np.array([d["thr"] for d in all_dets], dtype=np.float32)
            m["contra_good_min"] = np.array([d["good_min"] for d in all_dets], dtype=np.float32)
            m["contra_bad_sc"] = np.array([d["bad_sc"] for d in all_dets], dtype=np.float32)
            m["contra_zoomed"] = np.array([d["zoomed"] for d in all_dets], dtype=bool)
            meta["n_contrastive"] = len(all_dets)
            if log:
                log(f"contrastive update: added {len(new_dets)} failure detector(s) -> {len(all_dets)} total (0 LOO false alarms)")
        elif log:
            log("contrastive update: no new cleanly separable failure detector found (kept existing model intact)")

    return m


def _patch_mat(img_rgb):
    """RGB image -> (G, G, 5) local LAB + texture descriptor [L, a, b, std_L, grad] with zero positional bias."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy) * 0.25
    m_lab = cv2.resize(lab, (G, G), interpolation=cv2.INTER_AREA)
    m_L2 = cv2.resize(L * L, (G, G), interpolation=cv2.INTER_AREA)
    std_L = np.sqrt(np.maximum(0.0, m_L2 - m_lab[..., 0] ** 2))
    m_g = cv2.resize(grad, (G, G), interpolation=cv2.INTER_AREA)
    return np.stack([m_lab[..., 0], m_lab[..., 1], m_lab[..., 2], std_L, m_g], axis=-1).astype(np.float32)


_W_MAT = np.array([0.25, 2.5, 2.5, 1.8, 1.2], np.float32)   # material match across illumination gradients
_W_CHK = np.array([0.80, 2.5, 2.5, 1.8, 1.2], np.float32)   # same-frame verification (full brightness + chroma + texture)


def _learn_self_bg(states, zones, changed):
    """Learn per-cell distant static background anchors from good runs so cross-session lighting shifts on bare
    surfaces (table, desk mat) are recognised within-frame without ever absorbing real objects."""
    if not SELF_BG or len(states) < 3 or any(s.get("end_img") is None for s in states):
        return {}
    if float(np.std(states[0]["end_img"])) < 5.0:           # constant synthetic test image
        return {}
    n = len(states)
    tE = np.stack([s["E"] for s in states])
    tVs = np.stack([s["valid_s"] for s in states])
    tVe = np.stack([s["valid_e"] for s in states])
    tM = np.stack([_patch_mat(s["end_img"]) for s in states])
    za = np.any(zones, axis=0) if len(zones) else np.zeros((G, G), bool)
    pool = (changed.mean(0) < 0.1) & (tVs.mean(0) > 0.8) & (tVe.mean(0) > 0.8) & ~za
    pool_idx = np.flatnonzero(pool.ravel())
    if len(pool_idx) < SELF_BG_K + 4:
        return {}
    py, px = np.divmod(pool_idx, G)
    gy, gx = np.divmod(np.arange(G * G), G)
    dist2 = (gy[:, None] - py[None, :]) ** 2 + (gx[:, None] - px[None, :]) ** 2
    F_mat = (tM * _W_MAT).reshape(n, G * G, 5)
    avg_d = np.zeros((G * G, len(pool_idx)), np.float32)
    for r in range(n):
        avg_d += np.linalg.norm(F_mat[r][:, None, :] - F_mat[r][pool_idx][None, :, :], axis=-1)
    avg_d = np.where(dist2 >= SELF_BG_DIST ** 2, avg_d / n, 1e6)
    k_store = min(SELF_BG_STORE, len(pool_idx))
    anchors = pool_idx[np.argsort(avg_d, axis=1)[:, :k_store]]
    anc_top = anchors[:, :SELF_BG_K]
    d_mat = np.stack([np.median(np.linalg.norm(F_mat[r][:, None, :] - F_mat[r][anc_top], axis=-1), axis=1) for r in range(n)])
    p90_mat = np.percentile(d_mat, 90, axis=0).reshape(G, G)
    F_chk = (tM * _W_CHK).reshape(n, G * G, 5)
    d_chk = np.stack([np.median(np.linalg.norm(F_chk[r][:, None, :] - F_chk[r][anc_top], axis=-1), axis=1) for r in range(n)])
    p90_chk = np.percentile(d_chk, 90, axis=0).reshape(G, G)
    bg_end = tE.mean(0)
    bg_end /= np.maximum(np.linalg.norm(bg_end, axis=-1, keepdims=True), 1e-8)
    flat = (np.median(tM[..., 3], axis=0) < SELF_BG_FLAT) & (np.median(tM[..., 4], axis=0) < SELF_BG_FLAT)
    return dict(
        self_bg_anc=anchors.astype(np.int16),
        self_bg_mat=p90_mat.astype(np.float16),
        self_bg_chk=p90_chk.astype(np.float16),
        self_bg_end=bg_end.astype(np.float16),
        self_bg_L=tM[..., 0].mean(0).astype(np.float16),
        self_bg_pool=pool,
        self_bg_flat=flat,
    )


def _local_flat_bg(model, s, rc=None):
    """Per-cell mask of flat bare-background cells confirmed against THIS run's own distant static anchors
    in chroma & texture (allowing localized soft-shadow brightness shifts without absorbing real objects)."""
    if not SELF_BG or "self_bg_anc" not in model or s.get("end_img") is None:
        return None
    if float(np.std(s["end_img"])) < 5.0:
        return None
    rM = _patch_mat(s["end_img"])
    if rc is None:
        rc = _changed(s)
    rF = (rM * _W_MAT).reshape(G * G, 5)
    anc = model["self_bg_anc"].astype(np.int32)
    ok_a = (~rc & s["valid_e"]).ravel()
    med_m = np.full(G * G, 1e6, np.float32)
    for p in range(G * G):
        valid_a = anc[p][ok_a[anc[p]]][:SELF_BG_K]
        if len(valid_a) >= 3:
            med_m[p] = float(np.median(np.linalg.norm(rF[p] - rF[valid_a], axis=-1)))
    med_m = med_m.reshape(G, G)
    p90_mat = model["self_bg_mat"].astype(np.float32)
    flat_ok = model["self_bg_flat"].astype(bool) & (rM[..., 3] < SELF_BG_FLAT) & (rM[..., 4] < SELF_BG_FLAT)
    return (p90_mat <= SELF_BG_MAT) & flat_ok & (med_m <= np.maximum(SELF_BG_MAT, p90_mat + 6.0)) & s["valid_e"]


def _apply_self_bg(model, s):
    """When a run has a genuine cross-session lighting shift on static background pixels, replace DINOv2 end features
    ONLY on flat background-like cells confirmed to match this run's own distant static background anchors."""
    if not SELF_BG or "self_bg_anc" not in model or s.get("end_img") is None:
        return s
    if float(np.std(s["end_img"])) < 5.0:
        return s
    rM = _patch_mat(s["end_img"])
    rc = _changed(s)
    pool = model["self_bg_pool"].astype(bool)
    L_t = model["self_bg_L"].astype(np.float32)
    L_b = rM[..., 0]
    mid = pool & ~rc & s["valid_e"] & (L_t >= 25.0) & (L_t <= 235.0)
    if int(mid.sum()) < 20:
        return s
    luma_shift = float(np.median(np.abs(L_b[mid] - L_t[mid])))
    if luma_shift < SELF_BG_LUMA:                           # same lighting session: stay 100% untouched
        return s
    rF = (rM * _W_CHK).reshape(G * G, 5)
    anc = model["self_bg_anc"].astype(np.int32)
    ok_a = (~rc & s["valid_e"]).ravel()
    med_b = np.full(G * G, 1e6, np.float32)
    for p in range(G * G):
        valid_a = anc[p][ok_a[anc[p]]][:SELF_BG_K]          # first K valid anchors (gracefully skips arm-occluded ones)
        if len(valid_a) >= 3:
            med_b[p] = float(np.median(np.linalg.norm(rF[p] - rF[valid_a], axis=-1)))
    med_b = med_b.reshape(G, G)
    p90_mat = model["self_bg_mat"].astype(np.float32)
    p90_chk = model["self_bg_chk"].astype(np.float32)
    flat_ok = model["self_bg_flat"].astype(bool) & (rM[..., 3] < SELF_BG_FLAT) & (rM[..., 4] < SELF_BG_FLAT)
    is_own_bg = (p90_mat <= SELF_BG_MAT) & flat_ok & (med_b <= np.maximum(SELF_BG_CHK, p90_chk + 8.0)) & s["valid_e"]
    if not is_own_bg.any():
        return s
    bg_end = model["self_bg_end"].astype(np.float32)
    return dict(s, E=np.where(is_own_bg[..., None], bg_end, s["E"]).astype(np.float32))


def _pool(F):
    """(G, G, D) -> (G/2, G/2, D) unit vectors: a small start picture, to find the good run that started most alike."""
    v = F.reshape(G // 2, 2, G // 2, 2, -1).mean((1, 3))
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def pick_ref(model, s):
    """The taught good run whose start looks most like this run's start (the A side of the video report)."""
    runs = model["meta"]["runs"]
    if not runs:
        return None
    if "S_small" not in model:                       # file taught before this was stored
        return runs[0]
    sims = (model["S_small"].astype(np.float32) * _pool(s["S"])[None]).sum(-1).mean((1, 2))
    return runs[int(np.argmax(sims))]


def _pack_submodel(model, prefix=""):
    """Serialize a single-camera model dict into a flat dict of numpy arrays (with optional key prefix)."""
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(model["preview"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    out = {f"{prefix}preview": np.frombuffer(jpg, np.uint8)}
    if model.get("end_imgs") is not None and len(model["end_imgs"]) > 0:
        ei = model["end_imgs"]
        strip = np.concatenate([cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in ei], axis=1)
        _, sjpg = cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 80])
        out[f"{prefix}end_strip"] = np.frombuffer(sjpg, np.uint8)
        out[f"{prefix}end_strip_n"] = np.array(len(ei), dtype=np.int32)
    for k, v in model.items():
        if isinstance(v, np.ndarray) and k not in ("preview", "end_imgs"):
            out[f"{prefix}{k}"] = v
    return out


def _unpack_submodel(z, meta, prefix=""):
    """Deserialize a single-camera model from an npz archive using optional key prefix."""
    skip = {f"{prefix}meta", f"{prefix}preview", f"{prefix}end_strip", f"{prefix}end_strip_n"}
    m = {}
    for k in z.files:
        if prefix and not k.startswith(prefix):
            continue
        if k in skip:
            continue
        m[k[len(prefix):]] = z[k]
    m["meta"] = meta
    m["preview"] = cv2.cvtColor(cv2.imdecode(z[f"{prefix}preview"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    es_k, esn_k = f"{prefix}end_strip", f"{prefix}end_strip_n"
    if es_k in z.files and esn_k in z.files:
        n_im = int(z[esn_k])
        strip = cv2.cvtColor(cv2.imdecode(z[es_k], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if n_im > 0 and strip.shape[1] % n_im == 0:
            m["end_imgs"] = np.stack(np.split(strip, n_im, axis=1), axis=0)
    return m


def save(model, path):
    if model.get("multi_cam"):
        cams = list(model["cams"])
        meta = dict(model["meta"], multi_cam=True, cams=cams,
                    sub_metas={c: model["models"][c]["meta"] for c in cams})
        arrays = {"meta": np.array(json.dumps(meta))}
        for ci, c in enumerate(cams):
            arrays.update(_pack_submodel(model["models"][c], prefix=f"cam{ci}__"))
        with open(path, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        return
    arrays = {"meta": np.array(json.dumps(model["meta"]))}
    arrays.update(_pack_submodel(model, prefix=""))
    with open(path, "wb") as fh:          # open file handle: numpy keeps the name (no '.npz' appended)
        np.savez_compressed(fh, **arrays)


def load(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta.get("multi_cam"):
        cams = list(meta["cams"])
        sub_metas = meta["sub_metas"]
        models = {c: _unpack_submodel(z, sub_metas[c], prefix=f"cam{ci}__") for ci, c in enumerate(cams)}
        return dict(multi_cam=True, cams=cams, models=models, meta=meta)
    return _unpack_submodel(z, meta, prefix="")


def _is_moving_cam_name(name: str | None) -> bool:
    """Heuristic: camera names like 'wrist', 'left_wrist', 'hand', 'ego', 'head', 'gripper' are moving/wrist cameras."""
    if not name:
        return False
    low = str(name).lower()
    return any(tok in low for tok in ("wrist", "hand", "ego", "gripper", "eye_in_hand", "head_cam"))


def wrist_state(run, fps=10, cam=None):
    """Extract ego-motion-safe DINOv2 global + 16x16 patch sequence for a moving/wrist camera (no robot cut-out)."""
    from .core import fingerprints
    frames = run if isinstance(run, np.ndarray) else load_run(run, fps=fps, cam=cam)
    g_fp, p_fp = fingerprints(frames)
    g_fp = np.asarray(g_fp, dtype=np.float32)
    g_fp /= np.maximum(np.linalg.norm(g_fp, axis=-1, keepdims=True), 1e-8)
    p_fp = np.asarray(p_fp, dtype=np.float32).reshape(len(frames), 16, 16, -1)
    p_fp /= np.maximum(np.linalg.norm(p_fp, axis=-1, keepdims=True), 1e-8)
    tail = min(3, len(frames))
    end_p = p_fp[-tail:].mean(0)
    end_p /= np.maximum(np.linalg.norm(end_p, axis=-1, keepdims=True), 1e-8)
    return dict(
        G_seq=g_fp,                     # (T, D)
        end_p=end_p,                    # (16, 16, D)
        start_img=frames[0],
        end_img=frames[-1],
        n=len(frames),
        moving_cam=True,
    )


def teach_wrist(states: list[dict], runs=(), task="", fps=10, log=print, bad_states: list[dict] | None = None) -> dict:
    """Teach a moving/wrist-camera verifier from good runs using DTW-aligned key-moment checkpoints
    (15%, 35%, 55%, 75%, 95%) + LOO-calibrated 16x16 end-view patch bank + optional `--bad` contrastive probe."""
    from .core import compare
    n = len(states)
    if n < 2:
        raise ValueError("teach_wrist needs at least 2 good runs (3-5 recommended)")
    g0 = states[0]["G_seq"]
    L0 = len(g0)
    all_g = [g0]
    paths = [None]
    sa0, ea0 = 0, L0
    for r in range(1, n):
        gr = states[r]["G_seq"]
        # Align via DTW on global DINOv2 fingerprints
        try:
            res = compare((g0, np.zeros((L0, 1, g0.shape[-1]), np.float32)),
                          (gr, np.zeros((len(gr), 1, gr.shape[-1]), np.float32)),
                          fps=fps, fp="global", spatial=False)
            sa, ea = res["trim_a"]
            sb, eb = res["trim_b"]
            if r == 1:
                sa0, ea0 = sa, ea
            all_g.append(gr[sb:eb])
            paths.append(res["path"])
        except Exception:
            all_g.append(gr)
            paths.append([(int(round(t * (len(gr) - 1) / max(1, L0 - 1))), t) for t in range(len(gr))])
    all_g[0] = g0[sa0:ea0]
    L = len(all_g[0])

    # Frame-to-frame velocity on reference run to snap anchors to stable grasp/contact moments
    vel = np.ones(max(1, L), np.float32)
    if L > 2:
        vel[1:] = 1.0 - (all_g[0][1:] * all_g[0][:-1]).sum(-1)
        vel[0] = vel[1]

    vecs_list, bars_list, loos_list, fracs_list = [], [], [], []
    if L >= 6:
        for frac in (0.15, 0.35, 0.55, 0.75, 0.95):
            lo = max(0, int((frac - 0.06) * L))
            hi = min(L - 1, int((frac + 0.06) * L))
            t_a = int(lo + np.argmin(vel[lo:hi + 1])) if hi >= lo else int(np.clip(frac * L, 0, L - 1))
            m_vecs = []
            for r_idx in range(n):
                gr = all_g[r_idx]
                if r_idx == 0:
                    t_r = t_a
                else:
                    p = paths[r_idx]
                    best_pair = min(p, key=lambda ij: abs(ij[0] - t_a)) if p else (t_a, int(frac * (len(gr) - 1)))
                    t_r = int(np.clip(best_pair[1], 0, len(gr) - 1))
                w0, w1 = max(0, t_r - 1), min(len(gr), t_r + 2)
                v = gr[w0:w1].mean(0)
                v /= max(float(np.linalg.norm(v)), 1e-8)
                m_vecs.append(v)
            V = np.stack(m_vecs, axis=0)                                # (N, D)
            d_loo = [float(1.0 - (all_g[r_idx] @ np.delete(V, r_idx, axis=0).T).max()) for r_idx in range(n)]
            loo_max = max(d_loo)
            if loo_max > 0.30:                                          # view too varied at this moment -> skip
                continue
            bar = max(0.18, loo_max * 1.35 + 0.04)
            vecs_list.append(V.astype(np.float16))
            bars_list.append(bar)
            loos_list.append(loo_max)
            fracs_list.append(float(t_a) / max(1.0, float(L)))

    # Whole-frame global end-view bank (LOO-calibrated, box=None -> never draws bogus corner boxes on rotated wrist frames)
    end_g = np.stack([g[-min(3, len(g)):].mean(0) for g in all_g]).astype(np.float32)
    end_g /= np.maximum(np.linalg.norm(end_g, axis=-1, keepdims=True), 1e-8)
    end_loo = [float(1.0 - (end_g[r] @ np.delete(end_g, r, axis=0).T).max()) for r in range(n)]
    end_loo_max = max(end_loo)
    wrist_end_bar = max(0.22, end_loo_max * 1.40 + 0.05)

    # LOO-calibrated duration watchdog for moving/wrist cameras (catches stalled runs cleanly with box=None)
    durs = np.array([len(s["G_seq"]) / max(float(fps), 1e-6) for s in states], dtype=np.float32)
    over = max(0.0, max(float(durs[r] - np.delete(durs, r).max()) for r in range(n)))
    slow_bar = float(durs.max() + over)
    timeout_bar = max(slow_bar * 1.35, float(durs.max()) * 1.75)

    # Optional contrastive --bad probe on wrist global sequence (best-matching bad vs good end/contact)
    contra = {}
    if bad_states:
        u_g = end_g
        u_b = np.stack([bs["G_seq"][-min(3, len(bs["G_seq"])):].mean(0) for bs in bad_states])
        u_b /= np.maximum(np.linalg.norm(u_b, axis=-1, keepdims=True), 1e-8)
        u_bm = u_b.mean(0)
        u_bm /= max(float(np.linalg.norm(u_bm)), 1e-8)
        s_g_loo = []
        for r in range(n):
            ugo = np.delete(u_g, r, axis=0).mean(0)
            ugo /= max(float(np.linalg.norm(ugo)), 1e-8)
            wr = ugo - u_bm
            wn = float(np.linalg.norm(wr))
            s_g_loo.append(float(np.dot(u_g[r], wr / wn)) if wn > 1e-6 else -1.0)
        uga = u_g.mean(0)
        uga /= max(float(np.linalg.norm(uga)), 1e-8)
        wf = uga - u_bm
        wn = float(np.linalg.norm(wf))
        if wn > 1e-6:
            wf /= wn
            s_bm = float((u_b @ wf).max())
            s_gm = float(min(s_g_loo))
            if s_gm > s_bm + 0.08 and s_bm < -0.05:
                thr = min(-0.02, s_gm - 0.60 * (s_gm - s_bm))
                contra = dict(
                    wrist_contra_w=wf.astype(np.float32),
                    wrist_contra_thr=np.array(thr, dtype=np.float32),
                    wrist_contra_gmin=np.array(s_gm, dtype=np.float32),
                    wrist_contra_bsc=np.array(s_bm, dtype=np.float32),
                )

    meta = dict(version=1, moving_cam=True, task=task, runs=[str(x) for x in runs], n_runs=n, fps=fps,
                zones=[], n_checkpoints=len(vecs_list), has_contrastive=bool(contra),
                dur_lo=round(float(durs.min()), 2), dur_hi=round(float(durs.max()), 2),
                slow_bar=round(float(slow_bar), 2), timeout_bar=round(float(timeout_bar), 2))
    if log:
        log(f"taught wrist/moving camera from {n} good runs: {len(vecs_list)} key-moment checkpoint(s), "
            f"normal duration {durs.min():.1f}-{durs.max():.1f} s"
            + (" + 1 contrastive detector" if contra else ""))
    out = dict(
        meta=meta,
        wrist_end_g=end_g.astype(np.float16),
        wrist_end_bar=np.array(wrist_end_bar, dtype=np.float32),
        wrist_end_loo=np.array(end_loo_max, dtype=np.float32),
        preview=states[0]["end_img"],
        **contra,
    )
    if vecs_list:
        out.update(
            wrist_ckpt_vecs=np.stack(vecs_list, axis=0),
            wrist_ckpt_bar=np.array(bars_list, dtype=np.float32),
            wrist_ckpt_loo=np.array(loos_list, dtype=np.float32),
            wrist_ckpt_frac=np.array(fracs_list, dtype=np.float32),
        )
    return out


def check_wrist(model: dict, s: dict) -> list[dict]:
    """Verify a moving/wrist-camera run against a taught wrist model (key-moment checkpoints + end-view patch check)."""
    claims = []
    bg = s["G_seq"].astype(np.float32)
    if "wrist_ckpt_vecs" in model and len(model["wrist_ckpt_vecs"]) > 0 and len(bg) > 0:
        vecs = model["wrist_ckpt_vecs"].astype(np.float32)
        bars = model["wrist_ckpt_bar"].astype(np.float32)
        loos = model["wrist_ckpt_loo"].astype(np.float32)
        fracs = model["wrist_ckpt_frac"].astype(np.float32)
        for m in range(len(vecs)):
            d_best = float(1.0 - (bg @ vecs[m].T).max())
            if d_best > float(bars[m]):
                claims.append(dict(
                    kind="MISSED STEP",
                    box=None,
                    score=round(d_best / max(float(bars[m]), 1e-6), 3),
                    text=f"wrist checkpoint {m + 1} (~{float(fracs[m]):.0%} through task) was never reached",
                    evidence=f"closest wrist frame dist {d_best:.3f} > bar {float(bars[m]):.3f} (good runs <= {float(loos[m]):.3f}, learnt leave-one-out)",
                ))
    if "wrist_end_g" in model and len(bg) > 0:
        eg_bank = model["wrist_end_g"].astype(np.float32)
        e_cur = bg[-min(3, len(bg)):].mean(0)
        e_cur /= max(float(np.linalg.norm(e_cur)), 1e-8)
        d_end = float(1.0 - (e_cur @ eg_bank.T).max())
        bar_e = float(model["wrist_end_bar"])
        loo_e = float(model["wrist_end_loo"])
        if d_end > bar_e:
            claims.append(dict(
                kind="WRONG STATE",
                box=None,
                score=round(d_end / max(bar_e, 1e-6), 3),
                since="end",
                text=f"wrist final view looks unlike all {model['meta']['n_runs']} good runs",
                evidence=f"whole-view dist {d_end:.3f} > bar {bar_e:.3f} (good runs <= {loo_e:.3f}, learnt leave-one-out)",
            ))
    tbar = model["meta"].get("timeout_bar")
    if tbar is not None and len(bg) > 0:
        fps = float(model["meta"].get("fps", 10))
        dur = len(bg) / max(fps, 1e-6)
        hi = float(model["meta"].get("dur_hi", dur))
        lo = float(model["meta"].get("dur_lo", dur))
        if dur > float(model["meta"].get("slow_bar", tbar)):
            claims.append(dict(
                kind="SLOWER",
                box=None,
                score=round(dur / max(hi, 1e-6), 3),
                text=f"run duration {dur:.1f} s: slower than every good run ({lo:.1f}-{hi:.1f} s)",
                evidence=f"bar {float(model['meta'].get('slow_bar', tbar)):.1f} s, learnt leave-one-out",
            ))
    if "wrist_contra_w" in model and len(bg) > 0:
        u = bg[-min(3, len(bg)):].mean(0).astype(np.float32)
        u /= max(float(np.linalg.norm(u)), 1e-8)
        sc = float(np.dot(u, model["wrist_contra_w"].astype(np.float32)))
        thr = float(model["wrist_contra_thr"])
        if sc < thr:
            claims.append(dict(
                kind="KNOWN FAILURE",
                box=None,
                score=round(thr - sc, 3),
                since="end",
                text="wrist end view matches a taught failure pattern",
                evidence=f"good-vs-bad score {sc:.3f} < bar {thr:.3f} (good runs >= {float(model['wrist_contra_gmin']):.3f}, taught fail {float(model['wrist_contra_bsc']):.3f})",
            ))
    return claims


def teach_multi(states_by_cam: dict[str, list[dict]], runs=(), task="", log=print,
                bad_states_by_cam: dict[str, list[dict]] | None = None,
                moving_cams: set[str] | None = None, fps: int = 10) -> dict:
    """Teach a multi-camera bundle from synchronized cameras (supports both fixed and moving/wrist views)."""
    cams = list(states_by_cam.keys())
    if len(cams) < 2:
        raise ValueError("teach_multi needs at least 2 cameras")
    mc_set = set(moving_cams or ())
    models = {}
    for c in cams:
        clog = (lambda msg, _c=c: log(f"[{_c}] {msg}")) if log else None
        bads = (bad_states_by_cam or {}).get(c) or []
        if c in mc_set or (states_by_cam[c] and states_by_cam[c][0].get("moving_cam")):
            models[c] = teach_wrist(states_by_cam[c], runs=runs, task=task, fps=fps, log=clog, bad_states=bads)
        else:
            models[c] = teach(states_by_cam[c], runs=runs, task=task, log=clog, bad_states=bads)
    n = len(states_by_cam[cams[0]])
    meta = dict(version=2, multi_cam=True, cams=cams, moving_cams=[c for c in cams if models[c]["meta"].get("moving_cam")],
                task=task, runs=[str(x) for x in runs], n_runs=n)
    return dict(multi_cam=True, cams=cams, models=models, meta=meta)


def check_multi(bundle: dict, states_by_cam: dict[str, dict], small_parts: bool = False,
                ignore_distractors: bool = False) -> list[dict]:
    """Check a multi-camera run against a multi-camera `.teach` bundle; fuses fixed & wrist views and tags each claim."""
    claims = []
    for c in bundle["cams"]:
        if c not in states_by_cam:
            continue
        sub_m = bundle["models"][c]
        if sub_m["meta"].get("moving_cam"):
            sub_claims = check_wrist(sub_m, states_by_cam[c])
        else:
            sub_claims = check(sub_m, states_by_cam[c],
                               small_parts=small_parts, ignore_distractors=ignore_distractors)
        for cl in sub_claims:
            cl = dict(cl)
            cl["cam"] = c
            cl["text"] = f"[{c}] {cl['text']}"
            claims.append(cl)
    return claims


def _align_eval_to_demo(model, s, min_shift_px: float = 3.0):
    """Brightness-invariant ECC affine alignment from eval state `s` into `model['preview']`'s camera frame.

    Compensates for a bumped tripod / small camera shift between recording demos and running eval.
    Uses OpenCV Enhanced Correlation Coefficient (NCC) so it works on smooth tables and under lighting changes.
    No-op when the camera did not move (<= `min_shift_px`) or when NCC does not genuinely improve.
    """
    ref = model.get("preview")
    end_img = s.get("end_img")
    start_img = s.get("start_img")
    if ref is None or end_img is None or start_img is None:
        return s
    if ref.shape[:2] != end_img.shape[:2] or ref.ndim != 3:
        return s
    h, w = ref.shape[:2]
    if h < 48 or w < 48:
        return s
    g_ref = cv2.resize(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY), (w // 2, h // 2)).astype(np.float32)
    g_end = cv2.resize(cv2.cvtColor(end_img, cv2.COLOR_RGB2GRAY), (w // 2, h // 2)).astype(np.float32)
    r0, e0 = g_ref - float(g_ref.mean()), g_end - float(g_end.mean())
    denom = float(np.linalg.norm(r0) * np.linalg.norm(e0))
    if denom < 1e-6:
        return s
    cc0 = float((r0 * e0).sum() / denom)

    W_mat = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-4)
    try:
        cc1, W_mat = cv2.findTransformECC(g_ref, g_end, W_mat, cv2.MOTION_EUCLIDEAN, crit)
    except cv2.error:
        return s
    if not np.isfinite(cc1) or cc1 < cc0 + 0.02:
        return s

    W_full = W_mat.copy()
    W_full[:, 2] *= 2.0
    H3 = np.vstack([W_full, [0.0, 0.0, 1.0]]).astype(np.float64)
    try:
        H = np.linalg.inv(H3)
    except np.linalg.LinAlgError:
        return s

    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    warped_c = cv2.perspectiveTransform(corners, H).reshape(4, 2)
    if not cv2.isContourConvex(warped_c.astype(np.float32)):
        return s
    area_ratio = float(cv2.contourArea(warped_c.astype(np.float32))) / float(w * h)
    if not (0.75 <= area_ratio <= 1.35):
        return s
    disp = float(np.hypot(*(warped_c - corners.reshape(4, 2)).T).mean())
    if disp < min_shift_px or disp > 0.22 * max(h, w):
        return s

    fov = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST) > 127
    fov = cv2.erode(fov.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(fov.sum()) < 200:
        return s

    # Apply warp to start_img, end_img, validity masks, and re-extract 32x32 features
    start_w = cv2.warpPerspective(start_img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    end_w = cv2.warpPerspective(end_img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fov_g = _grid(fov)
    # Erode 1 grid cell inward from warp-padded edges (BORDER_REPLICATE keeps unpadded frame borders intact)
    # so BORDER_REPLICATE warp streaks never bleed into DINOv2 patches or 3x3 smoothing.
    fov_g = cv2.erode(fov_g.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE) > 0
    def _warp_grid(gm):
        up = cv2.resize(gm.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        wp = cv2.warpPerspective(up, H, (w, h), flags=cv2.INTER_NEAREST) > 127
        return _grid(wp) & fov_g

    F0, F1 = patch_tokens_reg_layers([start_w, end_w], layers=OBJ_LAYERS)
    out = dict(s)
    out.update(
        S=_fuse(F0), E=_fuse(F1),
        valid_s=_warp_grid(s["valid_s"]), valid_e=_warp_grid(s["valid_e"]),
        change=_pair_diff_32(None, None, F0, F1, rad=1),
        start_img=start_w, end_img=end_w,
        reach=_warp_grid(s["reach"]) if "reach" in s else np.zeros((G, G), bool),
        fov_g=fov_g,
        aligned_shift_px=round(disp, 1),
    )
    if DEPTH and "D_e" in s:
        out["D_s"], out["D_e"] = depth_maps([start_w, end_w])
    return out


# ---------------------------------------------------------------- check
def check(model, s, small_parts=False, ignore_distractors=False):
    """A run's state -> list of claims (kind, text, box, evidence), checked against the taught good runs."""
    drift = s.get("drift") or {}
    if drift.get("status") == "CAMERA_MOVED":
        return [dict(
            kind="CAMERA MOVED",
            type="failure",
            box=[0.0, 0.0, 1.0, 1.0],
            score=round(float(drift.get("shift_frac", 0.0)), 3),
            text=f"camera moved significantly since teach ({drift.get('dx', 0):+.0f}, {drift.get('dy', 0):+.0f} px, {drift.get('deg', 0):+.1f} deg) — re-align camera or re-teach",
            evidence=f"ECC correlation {drift.get('cc0', 0):.2f} -> {drift.get('cc1', 0):.2f} (limit {int(ALIGN_MAX_SHIFT*100)}% shift / {ALIGN_MAX_DEG:.0f} deg)",
        )]
    if drift.get("status") != "CORRECTED":
        s = _align_eval_to_demo(model, s)
    s = _apply_self_bg(model, s)
    meta, zones = model["meta"], model["zones"].astype(bool)
    E_bank = model["E_bank"].astype(np.float32)
    obj_desc, obj_zone = model["obj_desc"].astype(np.float32), model["obj_zone"]
    n_good, nz = meta["n_runs"], len(zones)
    changed = _changed(s)
    claims = []
    ws = model["workspace"].astype(bool) if "workspace" in model else np.ones((G, G), bool)

    zone_any = np.any(zones, axis=0) if nz else np.zeros((G, G), bool)
    # If an older .teach file has a saturated workspace (>90% of frame) and this eval has a localized
    # robot reach or task change, restrict UNEXPECTED checks to the dilated active workspace envelope.
    if float(ws.mean()) > 0.90:
        r_eval = s.get("reach", np.zeros((G, G), bool)).astype(bool)
        env = zone_any | (r_eval if 0.01 < float(r_eval.mean()) <= 0.72 else np.zeros((G, G), bool))
        if env.any():
            ws = ws & (cv2.dilate(env.astype(np.uint8), np.ones((2 * WIN + 1, 2 * WIN + 1), np.uint8)) > 0)
    near_zone = cv2.dilate(zone_any.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    short = []
    for z in range(nz):
        info, zm = meta["zones"][z], zones[z]
        vis = float(((s["valid_s"] & s["valid_e"]) & zm).sum()) / max(int(zm.sum()), 1)
        if vis < ZONE_VIS_MIN:
            continue                                     # arm occludes this region; cannot reliably claim incomplete
        fill, lo = int((changed & zm).sum()), min(info["fills"])
        if fill < SHORT_FRAC * lo:
            short.append(f"region {info['id']} ({info['where']})")
            claims.append(dict(kind="INCOMPLETE", box=info["box"], score=round(fill / max(lo, 1), 3), since="end",
                               zone_idx=z, fill=fill, lo=lo, hi=max(info["fills"]),
                               text=f"region {info['id']} ({info['where']}) changed much less than in good runs",
                               evidence=f"{fill} changed cells; good runs {lo}-{max(info['fills'])}"))

    # End state vs good runs' end states; and, at the same spots, this run's START vs good runs' end states:
    # occupied at the start AND at the end = the things there were never put away.
    # Only compare cells actually observed unoccluded in at least half of the taught good runs (never flag
    # cells permanently occluded by a parked robot arm in the teach bank as "differing from all good runs").
    bank_seen = model["Ve_bank"].astype(np.float32).mean(0) >= 0.5
    ve_cmp = s["valid_e"] & bank_seen
    vs_cmp = s["valid_s"] & bank_seen
    raw = np.where(ve_cmp, 1.0 - window_max_sim(s["E"], E_bank, model["Ve_bank"]), 0.0)
    raw0 = np.where(vs_cmp, 1.0 - window_max_sim(s["S"], E_bank, model["Ve_bank"]), 0.0)
    d = np.where(ve_cmp, _box3_smooth(raw, ve_cmp)[0], 0.0)
    d0 = np.where(vs_cmp, _box3_smooth(raw0, vs_cmp)[0], 0.0)
    # Second channel: depth, with its own leave-one-out bar. A spot is judged by the stronger channel relative to its
    # bar: 1.0 = as far as the worst held-out good run went, in look or in depth.
    use_depth = DEPTH and "depth_thr" in model and "D_e" in s
    ratio, ratio0 = d / model["left_thr"], d0 / model["left_thr"]
    if use_depth:
        Db, Vb = list(model["D_bank"]), list(model["Ve_bank"])
        dd = np.where(ve_cmp, _box3_smooth(window_min_absdiff(s["D_e"], Db, Vb), ve_cmp)[0], 0.0)
        dd0 = np.where(vs_cmp, _box3_smooth(window_min_absdiff(s["D_s"], Db, Vb), vs_cmp)[0], 0.0)
        ratio, ratio0 = np.maximum(ratio, dd / model["depth_thr"]), np.maximum(ratio0, dd0 / model["depth_thr"])

    def ev(comp):
        e = f"look {float(d[comp].max()):.2f} vs at most {float(model['left_thr'][comp].min()):.2f}"
        if use_depth:
            e += f", depth {float(dd[comp].max()):.2f} vs at most {float(model['depth_thr'][comp].min()):.2f}"
        return e + f" in {n_good} good runs (leave-one-out)"
    ones = np.ones((G, G), np.float32)
    local_flat_bg = _local_flat_bg(model, s, rc=changed)
    task_obj_bank = model["task_obj_bank"].astype(np.float32) if "task_obj_bank" in model else None
    has_task_bank = task_obj_bank is not None and len(task_obj_bank) > 0
    ws_scan = np.ones((G, G), bool) if (ignore_distractors and has_task_bank) else ws
    found = []
    for c in _components((ratio > 1.0) & ve_cmp & ~near_zone & ws_scan):
        # Suppress purely flat featureless shadow gradients whose cells all match this frame's own bare background
        if local_flat_bg is not None and bool(local_flat_bg[c].all()):
            continue
        found.append((c, ratio, ratio0, ones, vs_cmp, s["end_img"], ev(c)))
    taken = np.zeros((G, G), bool)
    for c, *_ in found:
        taken |= cv2.dilate(c.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if small_parts and "left_thr_fine" in model and "E_fine" in s:     # opt-in: small things, full-resolution grid
        g2 = s["E_fine"].shape[0]
        up = lambda m: cv2.resize(m.astype(np.uint8), (g2, g2), interpolation=cv2.INTER_NEAREST) > 0
        Ebf, Vbf, wf = model["E_fine_bank"].astype(np.float32), model["Ve_fine_bank"], WIN * g2 // G
        vef_cmp = s["valid_e_fine"] & (Vbf.astype(np.float32).mean(0) >= 0.5)
        vsf_cmp = s["valid_s_fine"] & (Vbf.astype(np.float32).mean(0) >= 0.5)
        rawf = np.where(vef_cmp, 1.0 - window_max_sim(s["E_fine"], Ebf, Vbf, win=wf), 0.0)
        raw0f = np.where(vsf_cmp, 1.0 - window_max_sim(s["S_fine"], Ebf, Vbf, win=wf), 0.0)
        found += [(c, rawf, raw0f, model["left_thr_fine"], vsf_cmp, s["end_img_fine"],
                   f"look {float(rawf[c].max()):.2f} vs at most {float(model['left_thr_fine'][c].min()):.2f} in {n_good} "
                   f"good runs (leave-one-out, full-resolution grid)") for c in _components(
            (rawf > model["left_thr_fine"]) & vef_cmp & up(~near_zone) & ~up(taken) & up(ws), min_cells=SMALL_CELLS)]
    elif small_parts and "left_thr_raw" in model:   # older files: coarse unsmoothed map, its own learnt bar
        found += [(c, raw, raw0, model["left_thr_raw"], vs_cmp, s["end_img"],
                   f"look {float(raw[c].max()):.2f} vs at most {float(model['left_thr_raw'][c].min()):.2f} in {n_good} "
                   f"good runs (leave-one-out)") for c in _components(
            (raw > model["left_thr_raw"]) & ve_cmp & ~near_zone & ~taken & ws, min_cells=SMALL_CELLS)]
    for comp, dm, dm0, bar, vs, img, evid in found:
        box, peak = _box(comp), float(dm[comp].max())
        seen0 = comp & vs
        from_start = bool(seen0.any()) and float(dm0[seen0].mean()) > float(bar[seen0].mean())
        ch_grid = changed if comp.shape == changed.shape else (
            cv2.resize(changed.astype(np.uint8), comp.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        )
        changed_in_run = bool((ch_grid & comp).any())
        unchanged_static = (not changed_in_run) and (from_start or bool(seen0.any()))
        # Within-run change + demo task-object appearance gate:
        # 1) Changed during the eval run (START != END) -> always flag (dropped / knocked-over object).
        # 2) Unchanged during the eval run (START == END) -> only flag if it matches a demo task object
        #    (leftover item never picked up) or sits on a flat bare surface where demos had no fixture.
        if (unchanged_static or ignore_distractors) and has_task_bank:
            feat_e = s["E"] if comp.shape == (G, G) else s.get("E_fine", s["E"])
            c_mask = comp if comp.shape == feat_e.shape[:2] else (
                cv2.resize(comp.astype(np.uint8), feat_e.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            )
            e_vecs = feat_e[c_mask].astype(np.float32)
            if len(e_vecs):
                # Pool over the core (top-half strongest diff) cells so halo pixels around thin objects don't dilute appearance
                if c_mask.shape == dm.shape and len(e_vecs) >= 4:
                    dm_c = dm[c_mask]
                    core = dm_c >= float(np.median(dm_c))
                    if core.any():
                        e_vecs = e_vecs[core]
                e_mean = e_vecs.mean(0)
                e_mean /= max(float(np.linalg.norm(e_mean)), 1e-8)
                obj_sim = float((task_obj_bank @ e_mean).max())
            else:
                obj_sim = 0.0
            if obj_sim < TASK_OBJ_SIM:
                if ignore_distractors:
                    continue
                flat_demo = model.get("self_bg_flat")
                on_flat_mat = False
                if flat_demo is not None:
                    fm = flat_demo.astype(bool)
                    cm32 = comp if comp.shape == (G, G) else (
                        cv2.resize(comp.astype(np.uint8), (G, G), interpolation=cv2.INTER_NEAREST) > 0
                    )
                    on_flat_mat = bool(cm32.any()) and float(fm[cm32].mean()) >= 0.6
                if not on_flat_mat:
                    continue
        what = f"{colour(img, box)} area"
        text = (f"{what} here ({where(box)}) at the end; already present at the start (unchanged)"
                if (from_start or unchanged_static) else f"{what} here ({where(box)}) at the end; changed or appeared during the run")
        text += f"; differs from all {n_good} good runs at the end"
        if short:
            text += f", and {' and '.join(short)} changed much less than in good runs"
        claims.append(dict(kind="UNEXPECTED", text=text, box=box, score=round(peak, 3),
                           since="start" if (from_start or unchanged_static) else "end", evidence=evid))
    claims.sort(key=lambda c: c["kind"] != "UNEXPECTED")        # outside-region claims first, then task regions
    if meta.get("wrong_thr") is not None:
        w_thr = max(float(meta["wrong_thr"]), WRONG_MARGIN)
        for z, comp, v in _objects(s, zones):
            m, other = _margin(v, z, obj_desc, obj_zone)
            if m > w_thr:
                info, box = meta["zones"][z], _box(comp)
                claims.append(dict(kind="WRONG TARGET", box=box, score=round(m, 3),
                                   text=f"{colour(s['end_img'], box)} item in region {info['id']} ({info['where']}); "
                                        f"it looks like what good runs leave in region {other + 1} ({meta['zones'][other]['where']})",
                                   evidence=f"look-alike margin {m:+.2f} vs at most {w_thr - WRONG_MARGIN:+.2f} "
                                            f"for any good-run item (leave-one-out over {meta['n_objects']} items)"))
    if VANISH and meta.get("vanish_bar") is not None:    # left its place, arrived nowhere (worse than any good run)
        for comp, best in departures_and_matches(s, d, d0, model["left_thr"], ~near_zone & ws, np.ones((G, G), bool)):
            if best < meta["vanish_bar"]:
                box = _box(comp)
                claims.append(dict(kind="VANISHED", box=box, score=round(best, 3),
                                   text=f"{colour(s['start_img'], box)} object(s) left this place ({where(box)}) and "
                                        f"are not visible anywhere at the end",
                                   evidence=f"best look match with anything that arrived {best:.2f}; in the "
                                            f"{n_good} good runs every thing that left matched at least "
                                            f"{meta['vanish_bar']:.2f} ({meta['n_departures']} departures)"))
    if ZONE_LOOK and nz and "zone_layouts" in model:     # two-scale region layout (4x4 spatial + 1x1 content)
        L = model["zone_layouts"].astype(np.float32)
        L1 = model["zone_contents"].astype(np.float32) if "zone_contents" in model else None
        c_bars = meta.get("zone_content_bar")
        for z in range(nz):
            vis_e = float((s["valid_e"] & zones[z]).sum()) / max(int(zones[z].sum()), 1)
            if vis_e < ZONE_VIS_MIN:
                continue                                 # arm occludes this region at end; avoid all-zero layout vector
            dist = 1.0 - float(np.max(L[:, z] @ zone_layout(s["E"], s["valid_e"], zones[z], k=4)))
            bar = max(float(meta["zone_look_bar"][z]), LAYOUT_FLOOR)
            r4 = dist / bar
            if L1 is not None and c_bars is not None and z < len(c_bars):
                dist1 = 1.0 - float(np.max(L1[:, z] @ zone_layout(s["E"], s["valid_e"], zones[z], k=1)))
                bar1 = max(float(c_bars[z]), CONTENT_FLOOR)
                r1 = dist1 / bar1
                fired = (r4 > LAYOUT_STRONG) or (r4 > 1.25 and r1 > 1.25) or (r1 > CONTENT_STRONG)
                score = round(max(r4, r1), 3)
                ev_str = (f"layout {dist:.3f} vs {bar:.3f} ({r4:.2f}x), "
                          f"content {dist1:.3f} vs {bar1:.3f} ({r1:.2f}x)")
            else:
                fired = r4 > 1.0
                score = round(r4, 3)
                ev_str = f"layout distance {dist:.3f} vs at most {bar:.3f} (worst held-out good run x 1.1)"
            if fired:
                info = meta["zones"][z]
                claims.append(dict(kind="WRONG LAYOUT", box=info["box"], score=score,
                                   text=f"region {info['id']} ({info['where']}): overall arrangement at the end is unlike every "
                                        f"good run's",
                                   evidence=ev_str))
    if SPOTS and nz and "arr_bank" in model:    # inside a zone, but not where the good runs put things
        arrb, tk = model["arr_bank"].astype(bool), np.ones((2 * SPOT_TOL + 1, 2 * SPOT_TOL + 1), np.uint8)
        mine = changed & zone_any
        zone_of = lambda comp: meta["zones"][int(np.argmax([(comp & z).sum() for z in zones]))]
        for comp in _components(mine & ~(cv2.dilate(arrb.any(0).astype(np.uint8), tk) > 0), meta["spot_novel_max"] + 1):
            info, box = zone_of(comp), _box(comp)
            claims.append(dict(kind="WRONG SPOT", box=box, score=int(comp.sum()),
                               text=f"{colour(s['end_img'], box)} area in region {info['id']} ({info['where']}), where "
                                    f"({where(box)}) no good run changes",
                               evidence=f"{int(comp.sum())} cells used by none of the {n_good} good runs; a held-out good "
                                        f"run had at most {meta['spot_novel_max']}"))
        for comp in _components(arrb.all(0) & ~(cv2.dilate(mine.astype(np.uint8), tk) > 0), meta["spot_missing_max"] + 1):
            info, box = zone_of(comp), _box(comp)
            claims.append(dict(kind="SPOT EMPTY", box=box, score=int(comp.sum()),
                               text=f"region {info['id']} ({info['where']}): the spot every good run changes ({where(box)}) "
                                    f"is unchanged in this run",
                               evidence=f"{int(comp.sum())} cells filled in all {n_good} good runs; a held-out good run "
                                        f"missed at most {meta['spot_missing_max']}"))
    if IN_ZONE and nz:              # the region's end state itself (wrong pose, state, or shape), same bars
        wrong = np.zeros((G, G), bool)
        for c in claims:
            if c["kind"] in ("WRONG TARGET", "WRONG SPOT"):
                b = c["box"]
                wrong[int(b[1] * G):int(np.ceil(b[3] * G)), int(b[0] * G):int(np.ceil(b[2] * G))] = True
        for comp in _components((ratio > 1.0) & s["valid_e"] & near_zone & ws & ~wrong):
            info, box = meta["zones"][int(np.argmax([(comp & z).sum() for z in zones]))], _box(comp)
            claims.append(dict(kind="WRONG STATE", box=box, score=round(float(ratio[comp].max()), 3),
                               text=f"{colour(s['end_img'], box)} area in region {info['id']} ({info['where']}): "
                                    f"the end here looks unlike every good run's end", evidence=ev(comp)))
    # If a region had low start->end change ONLY because it ALREADY started in the goal end state (and ends
    # matching the good runs, with no WRONG STATE / WRONG LAYOUT / WRONG TARGET there), report amber ALREADY DONE.
    if nz and "S_small" in model and any(c["kind"] == "INCOMPLETE" for c in claims):
        Sb = list(model["S_small"].astype(np.float32))
        d_to_sg = 1.0 - window_max_sim(_pool(s["S"]), Sb, [np.ones((G // 2, G // 2), bool)] * len(Sb), win=1)
        reg_bad_kinds = ("WRONG STATE", "WRONG LAYOUT", "WRONG TARGET", "WRONG SPOT", "SPOT EMPTY")
        for c in claims:
            if c["kind"] != "INCOMPLETE" or "zone_idx" not in c:
                continue
            z = c["zone_idx"]
            info, zm = meta["zones"][z], zones[z]
            zb = info["box"]
            end_bad = any(
                x["kind"] in reg_bad_kinds and x.get("box") and _touch(x["box"], zb, m=0.0)
                for x in claims
            )
            if end_bad:
                continue
            zm_v = zm & s["valid_s"]
            zm16 = zm.reshape(G // 2, 2, G // 2, 2).any((1, 3))
            if not zm_v.any() or not zm16.any():
                continue
            d_eg = float(raw0[zm_v].mean())
            d_sg = float(d_to_sg[zm16].mean())
            if d_eg + 0.08 < d_sg:
                c.update(
                    kind="ALREADY DONE", type="difference", box=None,
                    text=f"region {info['id']} ({info['where']}) was already in the goal state at the start and matches good runs at the end",
                    evidence=f"{c['fill']} changed cells (good runs {c['lo']}-{c['hi']}); start matched taught end {d_eg:.2f} vs taught start {d_sg:.2f}",
                )
    # Stuck-arm end-state check: if the robot arm ends obstructing a large swath of the visible workspace
    # that was clear in good runs (e.g. stalled over a target object), flag INCOMPLETE.
    if s.get("arm_end") is not None and not any(c["kind"] in ("INCOMPLETE", "UNEXPECTED") for c in claims):
        in_fov = s.get("fov_g", np.ones((G, G), bool)).astype(bool)
        vb = model["Ve_bank"].astype(bool)
        ws_full = model["workspace"].astype(bool) if "workspace" in model else np.ones((G, G), bool)
        bank_clear = (vb.astype(np.float32).mean(0) >= 0.8) & ws_full & in_fov
        if int(bank_clear.sum()) >= 100:
            good_occ = [int(((~vb[r]) & bank_clear).sum()) for r in range(len(vb)) if float(vb[r].mean()) >= 0.5]
            occ_bar = max(100, int(2.5 * (max(good_occ) if good_occ else 0)) + 40)
            arm_occ = (~s["valid_e"].astype(bool)) & bank_clear
            occ_n = int(arm_occ.sum())
            if occ_n >= occ_bar and (occ_n / float(bank_clear.sum())) >= 0.12:
                comps = _components(arm_occ, min_cells=20)
                big = max(comps, key=lambda m: int(m.sum())) if comps else arm_occ
                box = _box(big)
                claims.append(dict(
                    kind="INCOMPLETE", box=box, score=round(occ_n / float(bank_clear.sum()), 3), since="end",
                    text=f"robot arm remained obstructing the workspace ({where(box)}) at the end, unlike all {n_good} good runs",
                    evidence=f"{occ_n} occluded workspace cells ({occ_n / float(bank_clear.sum()):.0%}); good runs at most {max(good_occ) if good_occ else 0}",
                ))
    if not any(c["kind"] in ("INCOMPLETE", "UNEXPECTED", "WRONG STATE", "WRONG LAYOUT") for c in claims):
        claims += _check_region_zoom(model, s, claims, zones, ignore_distractors=ignore_distractors)
    if not any(c["kind"] == "INCOMPLETE" for c in claims):
        claims += _check_arm_end(model, s)
    claims += _check_contrastive(model, s, claims)
    for c in claims:
        for k in ("zone_idx", "fill", "lo", "hi"):
            c.pop(k, None)
    return claims


# ---------------------------------------------------------------- pictures and report
def draw(img, items, zones=(), workspace=None):
    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR).copy()
    h, w = out.shape[:2]
    if workspace is not None and not workspace.all():         # the taught workspace: nothing is reported outside it
        m = cv2.resize(workspace.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (255, 255, 255), 1)
    for z in zones:
        b = z["box"]
        cv2.rectangle(out, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (200, 160, 40), 1)
        lbl = f"region {z['id']}"
        (tw, th), _ = cv2.getTextSize(lbl, 0, 0.45, 1)
        tx = max(2, min(int(b[0] * w) + 3, w - tw - 3))
        ty = max(th + 2, min(int(b[1] * h) + 14, h - 4))
        cv2.putText(out, lbl, (tx, ty), 0, 0.45, (200, 160, 40), 1)
    col = {"UNEXPECTED": (40, 40, 230), "INCOMPLETE": (0, 165, 255), "WRONG TARGET": (200, 40, 200), "WRONG STATE": (178, 145, 8),
           "WRONG SPOT": (237, 58, 124), "SPOT EMPTY": (7, 98, 161), "WRONG LAYOUT": (144, 116, 14), "VANISHED": (60, 18, 190),
           "MISSED STEP": (12, 65, 194), "KNOWN FAILURE": (60, 18, 190)}
    for i, it in enumerate(items, 1):
        b = it.get("box")
        if not b or it.get("kind") == "WRONG LAYOUT":               # timing items & whole-region layout claims: no box
            continue
        cv2.rectangle(out, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), col.get(it["kind"], (0, 0, 255)), 2)
        num = str(i)
        (nw, nh), _ = cv2.getTextSize(num, 0, 0.6, 2)
        nx = max(2, min(int(b[0] * w) + 3, w - nw - 3))
        ny = max(nh + 2, min(int(b[3] * h) - 4, h - 4))
        cv2.putText(out, num, (nx, ny), 0, 0.6, col.get(it["kind"], (0, 0, 255)), 2)
    return out


def settled_at(frames, box, tail=5, floor=8.0):
    """First frame from which the box region looks like its final state and stays that way (pixel distance to the
    mean of the last `tail` frames, lightly smoothed). Anything passing over it (the arm) pushes this LATER, never
    earlier, so a box is never shown before what it marks is true."""
    h, w = frames.shape[1:3]
    x0, y0 = int(box[0] * w), int(box[1] * h)
    x1, y1 = max(x0 + 2, int(box[2] * w)), max(y0 + 2, int(box[3] * h))
    crops = np.stack([cv2.resize(f[y0:y1, x0:x1], (24, 24), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32)
    end = crops[-tail:].mean(0)
    dist = np.abs(crops - end).mean((1, 2, 3))
    dist = np.convolve(dist, np.ones(3) / 3, mode="same")
    thr = max(floor, 3.0 * float(np.median(dist[-tail:])))
    away = np.nonzero(dist[:-tail] > thr)[0]
    return int(away[-1] + 1) if len(away) else 0


def _global_fp(fp):
    """Extract `(T, D)` global DINOv2 fingerprint from either `(global, patch)` tuple or dict."""
    g = fp["global"] if isinstance(fp, dict) else fp[0]
    return np.asarray(g, dtype=np.float32)


def _learn_milestones(A_fp, good_items, fps=10):
    """Discover 1-3 stable mid-run milestones (~25%, 50%, 75% active progress) across DTW-aligned good runs
    and calibrate per-milestone leave-one-out distance bars (0 extra model passes; self-disables on chaotic stages)."""
    if len(good_items) < 3:
        return {}
    sa, ea = good_items[0][1]["trim_a"]
    L = ea - sa
    if L < 12:
        return {}
    ga = _global_fp(A_fp)[sa:ea]
    ga /= np.maximum(np.linalg.norm(ga, axis=-1, keepdims=True), 1e-8)
    all_g = [ga]
    paths = [None]
    for Gf, r in good_items:
        sb, eb = r["trim_b"]
        gb = _global_fp(Gf)[sb:eb]
        if len(gb) < 4:
            return {}
        gb /= np.maximum(np.linalg.norm(gb, axis=-1, keepdims=True), 1e-8)
        all_g.append(gb)
        paths.append(r["path"])
    n = len(all_g)
    # Frame-to-frame embedding velocity in reference run: snap each anchor to local motion minimum (stable sub-state)
    vel = np.ones(L, np.float32)
    if L > 2:
        vel[1:] = 1.0 - (ga[1:] * ga[:-1]).sum(-1)
        vel[0] = vel[1]
    vecs_list, bars_list, loos_list, fracs_list, tas_list = [], [], [], [], []
    for frac in (0.25, 0.50, 0.75):
        lo = max(1, int((frac - 0.08) * L))
        hi = min(L - 2, int((frac + 0.08) * L))
        if hi < lo:
            continue
        t_a = int(lo + np.argmin(vel[lo:hi + 1]))
        m_vecs = []
        for r_idx in range(n):
            gr = all_g[r_idx]
            if r_idx == 0:
                t_r = t_a
            else:
                p = paths[r_idx]
                best_pair = min(p, key=lambda ij: abs(ij[0] - t_a))
                t_r = int(np.clip(best_pair[1], 0, len(gr) - 1))
            w0, w1 = max(0, t_r - 1), min(len(gr), t_r + 2)
            v = gr[w0:w1].mean(0)
            v /= max(float(np.linalg.norm(v)), 1e-8)
            m_vecs.append(v)
        V = np.stack(m_vecs, axis=0)                                # (N, D)
        # Leave-one-out best-in-episode distance: zero timing-jitter false alarms
        d_loo = []
        for r_idx in range(n):
            others = np.delete(V, r_idx, axis=0)                    # (N-1, D)
            d_loo.append(float(1.0 - (all_g[r_idx] @ others.T).max()))
        loo_max = max(d_loo)
        if loo_max > 0.25:                                          # stage too varied across good runs: skip
            continue
        bar = max(0.18, loo_max * 1.45 + 0.05)
        vecs_list.append(V.astype(np.float16))
        bars_list.append(bar)
        loos_list.append(loo_max)
        fracs_list.append(float(t_a) / float(L))
        tas_list.append(float(sa + t_a) / float(fps))
    if not vecs_list:
        return {}
    return dict(
        milestone_vecs=np.stack(vecs_list, axis=0),                 # (M, N, D) float16
        milestone_bar=np.array(bars_list, dtype=np.float32),        # (M,)
        milestone_loo=np.array(loos_list, dtype=np.float32),        # (M,)
        milestone_frac=np.array(fracs_list, dtype=np.float32),      # (M,)
        milestone_ta=np.array(tas_list, dtype=np.float32),          # (M,)
    )


def _check_milestones(model, B_fp, trim_b, fps=10):
    """Verify that every learned mid-run milestone was reached somewhere during the run's active segment."""
    if "milestone_vecs" not in model or len(model["milestone_vecs"]) == 0:
        return []
    sb, eb = trim_b
    bg = _global_fp(B_fp)[sb:eb]
    if len(bg) == 0:
        return []
    bg = bg / np.maximum(np.linalg.norm(bg, axis=-1, keepdims=True), 1e-8)
    vecs = model["milestone_vecs"].astype(np.float32)
    bars = model["milestone_bar"].astype(np.float32)
    loos = model["milestone_loo"].astype(np.float32)
    fracs = model["milestone_frac"].astype(np.float32)
    tas = model["milestone_ta"].astype(np.float32)
    out = []
    for m in range(len(vecs)):
        d_best = float(1.0 - (bg @ vecs[m].T).max())
        if d_best > float(bars[m]):
            out.append(dict(
                kind="MISSED STEP",
                box=None,
                score=round(d_best / max(float(bars[m]), 1e-6), 3),
                text=f"mid-run milestone {m + 1} (~{float(fracs[m]):.0%} through task, ref {float(tas[m]):.1f} s) was never reached",
                evidence=f"closest frame dist {d_best:.3f} > bar {float(bars[m]):.3f} (good runs <= {float(loos[m]):.3f}, learnt leave-one-out)",
            ))
    return out


def teach_timing(runs, fps, cam, prof_path, out_milestones=None):
    """How long every part of the task normally takes (calibrate) and what normally varies mid-run (profile), learnt
    from the good runs against the first one (leave-one-out bars), plus each good run's active time in seconds."""
    from . import profile
    from .core import calibrate, compare, fingerprints
    A = fingerprints(load_run(runs[0], fps=fps, cam=cam))
    active = []
    good_items = []

    def goods():
        for g in runs[1:]:
            Gf = fingerprints(load_run(g, fps=fps, cam=cam))
            r = compare(A, Gf, fps=fps, spatial=False)
            if not active:
                active.append((r["trim_a"][1] - r["trim_a"][0]) / fps)       # the reference run itself
            active.append((r["trim_b"][1] - r["trim_b"][0]) / fps)
            good_items.append((Gf, r))
            yield Gf

    quiet = lambda *_a, **_k: None
    prof, light = profile.build(A, goods(), fps=fps, log=quiet)
    floor = calibrate(A, light, fps=fps, fp="global", log=quiet)
    profile.save(prof, prof_path)
    if out_milestones is not None:
        out_milestones.update(_learn_milestones(A, good_items, fps=fps))
    # Whole-run time bars, leave-one-out: how far a good run can fall outside the others' range.
    act = np.array(active, float)
    over = max(0.0, max(act[r] - np.delete(act, r).max() for r in range(len(act))))
    under = max(0.0, max(np.delete(act, r).min() - act[r] for r in range(len(act))))
    floor.update(ref=str(runs[0]), cam=cam, profile=Path(prof_path).name, active=[round(a, 2) for a in active],
                 slow_bar=round(float(act.max() + over), 2), fast_bar=round(float(act.min() - under), 2))
    return json.loads(json.dumps(floor, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def in_workspace(model, box):
    """At least half of the box lies in the taught workspace (always true for files taught without one)."""
    if "workspace" not in model:
        return True
    ws = model["workspace"].astype(bool)
    y0, y1 = int(box[1] * G), max(int(box[1] * G) + 1, int(np.ceil(box[3] * G)))
    x0, x1 = int(box[0] * G), max(int(box[0] * G) + 1, int(np.ceil(box[2] * G)))
    return float(ws[y0:y1, x0:x1].mean()) >= 0.5


def _touch(b1, b2, m=1 / 16):
    """Two boxes overlap or touch (one 16x16 cell of slack)."""
    return not (b1[2] + m < b2[0] or b2[2] + m < b1[0] or b1[3] + m < b2[1] or b2[3] + m < b1[1])


# A failure is a wrong end state; everything else (timing, a mid-run moment) is a difference from the good runs.
END_KINDS = ("UNEXPECTED", "INCOMPLETE", "WRONG TARGET", "WRONG STATE", "WRONG SPOT", "SPOT EMPTY", "WRONG LAYOUT", "VANISHED", "CAMERA MOVED", "TIMEOUT",
             "MISSED STEP", "KNOWN FAILURE",
             "NOT MOVED", "NOT PLACED", "DROPPED", "STILL HELD", "WRONG POSE", "EXTRA")      # the last six: --objects
OBJECTS_HELP = ("also follow every object the robot moves with SAM 2.1 (NOT MOVED, NOT PLACED, WRONG TARGET, DROPPED, "
                "STILL HELD, WRONG POSE, EXTRA); about 40 s per run on a cloud GPU, minutes on a laptop")


def lasting(changed, box, win=WIN):
    """Something stays different at this spot (+-win cells) between the start and the end picture. Dropped or moved
    things do; reflections, shadows and arm edges seen mid-run do not."""
    g = changed.shape[0]
    r0, r1 = max(0, int(box[1] * g) - win), min(g, int(np.ceil(box[3] * g)) + win)
    c0, c1 = max(0, int(box[0] * g) - win), min(g, int(np.ceil(box[2] * g)) + win)
    return bool(changed[r0:r1, c0:c1].any())


def group_unusual(items):
    """Mid-run UNUSUAL moments at the same spot -> one item per spot: from its first to its last moment, at its
    strongest level, over the union of their boxes. Many short blips at one place become one clear item."""
    groups = []
    for it in sorted(items, key=lambda x: x["b"][0]):
        g = next((g for g in groups if _touch(it["box"], g[0]["box"])), None)    # same spot as the first: no chaining
        if g is None:
            groups.append([it])
        else:
            g.append(it)
    out = []
    for g in groups:
        top = max(g, key=lambda x: x["score"])
        spans = []                                                  # the separate moments, in time order
        for x in sorted(g, key=lambda x: x["b"][0]):
            if spans and x["b"][0] <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], x["b"][1])
            else:
                spans.append([x["b"][0], x["b"][1]])
        out.append(dict(top, a=[min(x["a"][0] for x in g), max(x["a"][1] for x in g)], spans=spans,
                        b=[min(x["b"][0] for x in g), max(x["b"][1] for x in g)],
                        step=min(x["step"] for x in g), end_step=max(x["end_step"] for x in g),
                        box=[min(x["box"][0] for x in g), min(x["box"][1] for x in g),
                             max(x["box"][2] for x in g), max(x["box"][3] for x in g)],
                        frames=sum(x["frames"] for x in g), moments=len(g)))
    return sorted(out, key=lambda x: -x["score"])


def write_video_report(model, ref, run, fa, fb, claims, out, fps=10, res=None, floor_items=None, ref_note=None):
    """The usual side-by-side video report of A and B in sync. Each claim is drawn on B from the moment its spot
    reached its final state (`settled_at`) to the end; a zone that received too little is drawn on the last two
    seconds. `res` (A = the timing reference) and `floor_items` add the learnt timing and mid-run checks."""
    if res is None:
        from .core import compare
        res = compare(fa, fb, fps=fps, spatial=False)
        res["items"] = []             # timing against one good run is not part of a check: only taught items are shown
    (sa, ea), (sb, eb) = res["trim_a"], res["trim_b"]
    na, nb, w = ea - sa, eb - sb, int(2 * fps)
    end_only = {"INCOMPLETE", "STILL HELD", "NOT MOVED"}
    settle_kinds = {"UNEXPECTED", "WRONG TARGET", "WRONG STATE", "WRONG SPOT",
                    "NOT PLACED", "DROPPED", "WRONG POSE", "SLIGHT SHIFT", "POSE DIFF", "EXTRA"}
    items = []
    for c in claims:
        if c["kind"] not in R.COLORS:
            continue
        if c["kind"] in end_only:
            t0 = max(0, nb - 1 - w)
        elif c["kind"] == "ALREADY DONE":
            t0 = 0
        else:
            t_settle = min(nb - 1, settled_at(fb[sb:eb], c["box"])) if c.get("box") else 0
            if c.get("from_b") is not None:
                t_cand = int(np.clip(c["from_b"], 0, nb - 1))
                # Never draw an outcome box before the object/change has actually arrived & settled in `box`
                t0 = max(t_cand, t_settle) if c["kind"] in settle_kinds else t_cand
            else:
                t0 = t_settle
        frac = t0 / max(nb - 1, 1)
        when = "" if (c.get("from_b") is not None or c["kind"] == "ALREADY DONE") else f" (from B {(t0 + sb) / fps:.1f} s)"
        box = None if c["kind"] in ("WRONG LAYOUT", "ALREADY DONE") else c["box"]
        items.append(dict(kind=c["kind"], box=box, score=c.get("score", 0.0), info=False,
                          detail=f"{c['text']}{when} [{c['evidence']}]", track=c.get("track"),
                          track_f=c.get("track_f"), a=[int(frac * (na - 1)), na - 1], b=[t0, nb - 1]))
    res["spatial_items"] = list(res.get("spatial_items") or []) + items
    verdict = "FAIL" if any(c["kind"] in END_KINDS for c in claims) else "PASS"
    R.write_html(res, fa, fb, str(out), f"{ref} ({ref_note or 'taught good run that started most like B'})", run,
                 floor_items=floor_items, gated=True, verdict=verdict,
                 floor_note=f"checked against {model['meta']['n_runs']} taught good runs")


def _slug(run):
    p, _, ep = str(run).partition("#")
    return "".join(ch if ch.isalnum() else "_" for ch in Path(p).stem + (f"_ep{ep}" if ep else ""))


def _b64(bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(buf).decode()


def write_report(model, results, out):
    """One self-contained HTML page: what was taught, then every checked run with its claims and evidence."""
    import html as H
    meta = model["meta"]
    zl = "".join(f"<li>region {z['id']} ({z['where']}): receives things in {z['receives_in']}/{meta['n_runs']} good runs, "
                 f"{min(z['fills'])}-{max(z['fills'])} changed cells</li>" for z in meta["zones"]) or (
        "<li>no fixed end-state region (normal when objects return to their start spot or end in varying places; "
        "check still watches for unexpected leftovers and timing shifts &mdash; add <code>--objects</code> to track moved items)</li>"
    )
    cards = []
    li = lambda c: f"<li><b>{H.escape(c['kind'])}</b> {H.escape(c['text'])}<br><span class=ev>{H.escape(c['evidence'])}</span></li>"
    has_obj_model = bool(meta.get("objects"))
    for r in results:
        fl = [c for c in r["claims"] if c.get("type", "failure") in ("failure", "error")]   # end-state claims fail a run
        df = [c for c in r["claims"] if c.get("type", "failure") == "difference"]
        nt = r.get("notes") or []
        note_html = ""
        if not fl and nt:
            tip = " &mdash; open the video report to verify, or retry with <code>--objects</code> if something was missed." if not has_obj_model else " &mdash; open the video report to verify."
            note_html = f"<li class=ev>{len(nt)} mid-run moment(s) noted with no lasting grid change detected{tip}</li>"
        items = (("<li class=hd>Failed</li>" + "".join(map(li, fl)) if fl else "")
                 + ("<li class=hd>Differs from the good runs</li>" + "".join(map(li, df)) if df else "")) \
            or "<li class=ok>matches the good runs: nothing to report</li>"
        items += note_html
        img = f"<img src='data:image/jpeg;base64,{_b64(draw(r['end_img'], fl, meta['zones'], model.get('workspace')))}'>" if r.get("end_img") is not None else ""
        state, tag = ("bad", f"FAIL ({len(fl)})") if fl else (("diff", f"PASS &middot; {len(df)} diff") if df else ("good", "PASS"))
        link = f" <a href='{H.escape(r['href'])}'>open video report &rarr;</a>" if r.get("href") else ""
        cards.append(f"<section class='card {state}'><h2>{H.escape(r['name'])} <span class=tag>{tag}</span>{link}</h2>"
                     f"<div class=row>{img}<ul>{items}</ul></div></section>")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>diffvid check</title><style>
:root{{--bg:#f5f6f8;--card:#fff;--ink:#17202a;--muted:#5c6773;--line:#d9dee4}}
@media (prefers-color-scheme:dark){{:root{{--bg:#11151b;--card:#1a2029;--ink:#e6ebf0;--muted:#97a3b1;--line:#2c3644}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,Segoe UI,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:16px;display:grid;gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px}}
.card.bad{{border-left:5px solid #dc2626}} .card.good{{border-left:5px solid #16a34a}} .card.diff{{border-left:5px solid #d97706}}
.hd{{list-style:none;font-weight:600;margin:6px 0 0 -18px}}
h1{{font-size:20px;margin:0}} h2{{font-size:15px;margin:0 0 8px;word-break:break-all}}
.row{{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-start}} img{{width:min(440px,100%);border-radius:6px}}
ul{{margin:0;padding-left:18px;flex:1;min-width:240px}} li{{margin:4px 0}} .ev{{color:var(--muted);font-size:12.5px}}
.ok{{color:#16a34a;list-style:none}} .tag{{font-weight:400;color:var(--muted);font-size:12.5px}} .muted{{color:var(--muted)}}
</style></head><body><main>
<section class=card><h1>diffvid check</h1><div class=muted>{H.escape(meta.get('task') or '')}</div>
<p>Taught from {meta['n_runs']} good runs. The white outline is the workspace (where the arm reaches or things change in good runs); nothing outside it is reported. Task regions found:</p><ul>{zl}</ul>
{(f"<p>Normal active time {min(meta['timing']['active']):.1f}-{max(meta['timing']['active']):.1f} s; speed of every part "
  f"and mid-run look learnt against {H.escape(meta['timing']['ref'])}.</p>") if meta.get('timing') else
 "<p class=muted>Timing not learnt (needs 4+ good runs).</p>"}
<p class=muted>Red = failed: the end state is unlike every good run's (UNEXPECTED: an area outside the task regions differs from
every good run's end; INCOMPLETE: a task region changed much less from start to end; WRONG TARGET: an item in one task region
looks like what good runs leave in another; WRONG STATE / WRONG LAYOUT: a task region's local state or overall arrangement differs
from the good runs'). Amber = differs: slower or faster,
or a mid-run moment unlike the good runs at a spot that changed for good. Mid-run moments with no strong lasting grid change
(reflections, shadows, or subtle low-contrast objects) are only listed in the video report. Bars come from leave-one-out over the good runs.{"" if has_obj_model else " If an obvious failure was missed (such as a low-contrast or dropped object), re-run both <code>teach</code> and <code>check</code> with <code>--objects</code> (SAM 2.1 tracking) or try <code>--small-parts</code>."}</p></section>
{''.join(cards)}
</main></body></html>"""
    Path(out).write_text(page, encoding="utf-8")


def write_multi_report(bundle, results, out):
    """Self-contained HTML summary for multi-camera checks: shows all camera views side-by-side per run."""
    import html as H
    cams = bundle["cams"]
    meta = bundle["meta"]
    cards = []
    li = lambda c: f"<li><b>{H.escape(c['kind'])}</b> {H.escape(c['text'])}<br><span class=ev>{H.escape(c['evidence'])}</span></li>"
    for r in results:
        fl = [c for c in r["claims"] if c.get("type", "failure") in ("failure", "error")]
        df = [c for c in r["claims"] if c.get("type", "failure") == "difference"]
        items = (("<li class=hd>Failed</li>" + "".join(map(li, fl)) if fl else "")
                 + ("<li class=hd>Differs from the good runs</li>" + "".join(map(li, df)) if df else "")) \
            or "<li class=ok>all cameras match the good runs: nothing to report</li>"
        imgs_html = []
        end_imgs = r.get("end_imgs") or {}
        hrefs = r.get("hrefs") or {}
        for c in cams:
            if c not in end_imgs or end_imgs[c] is None:
                continue
            c_fl = [x for x in fl if x.get("cam") == c]
            sub_m = bundle["models"][c]
            b64 = _b64(draw(end_imgs[c], c_fl, sub_m["meta"]["zones"], sub_m.get("workspace")))
            if hrefs.get(c):
                h_url = H.escape(hrefs[c])
                vlink = f" &middot; <a href='{h_url}'>open video report &rarr;</a>"
                img_el = f"<a href='{h_url}'><img src='data:image/jpeg;base64,{b64}'></a>"
            else:
                vlink = ""
                img_el = f"<img src='data:image/jpeg;base64,{b64}'>"
            imgs_html.append(f"<figure><figcaption>{H.escape(c)}{vlink}</figcaption>{img_el}</figure>")
        state, tag = ("bad", f"FAIL ({len(fl)})") if fl else (("diff", f"PASS &middot; {len(df)} diff") if df else ("good", "PASS"))
        cards.append(f"<section class='card {state}'><h2>{H.escape(r['name'])} <span class=tag>{tag}</span></h2>"
                     f"<div class=cams>{''.join(imgs_html)}</div><ul>{items}</ul></section>")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>diffvid check (multi-camera)</title><style>
:root{{--bg:#f5f6f8;--card:#fff;--ink:#17202a;--muted:#5c6773;--line:#d9dee4}}
@media (prefers-color-scheme:dark){{:root{{--bg:#11151b;--card:#1a2029;--ink:#e6ebf0;--muted:#97a3b1;--line:#2c3644}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,Segoe UI,sans-serif}}
main{{max-width:1200px;margin:0 auto;padding:16px;display:grid;gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px}}
.card.bad{{border-left:5px solid #dc2626}} .card.good{{border-left:5px solid #16a34a}} .card.diff{{border-left:5px solid #d97706}}
.hd{{list-style:none;font-weight:600;margin:6px 0 0 -18px}}
h1{{font-size:20px;margin:0}} h2{{font-size:15px;margin:0 0 8px;word-break:break-all}}
.cams{{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:8px}}
figure{{margin:0;flex:1;min-width:260px;max-width:460px}} figcaption{{font-size:12px;color:var(--muted);margin-bottom:4px}}
img{{width:100%;border-radius:6px;display:block}}
ul{{margin:0;padding-left:18px}} li{{margin:4px 0}} .ev{{color:var(--muted);font-size:12.5px}}
.ok{{color:#16a34a;list-style:none}} .tag{{font-weight:400;color:var(--muted);font-size:12.5px}} .muted{{color:var(--muted)}}
</style></head><body><main>
<section class=card><h1>diffvid check (multi-camera fusion)</h1><div class=muted>{H.escape(meta.get('task') or '')}</div>
<p>Taught from {meta['n_runs']} good runs across {len(cams)} synchronized cameras: <b>{H.escape(', '.join(cams))}</b>. A run passes only when every camera view passes.</p></section>
{''.join(cards)}
</main></body></html>"""
    Path(out).write_text(page, encoding="utf-8")


def expand_runs(specs, episodes=None):
    """Videos, folders of videos, LeRobot datasets (local or Hub) or 'dataset#ep' -> list of run specs."""
    from .batch import _is_lerobot_dataset, _lerobot_total_episodes, _list_videos, parse_episodes
    out = []
    for s in specs:
        if "#" in str(s) or Path(str(s)).is_file() or ("," in str(s) and all(Path(p.strip()).is_file() for p in str(s).split(","))):
            out.append(str(s))
        elif _is_lerobot_dataset(s):
            eps = parse_episodes(episodes, total=None if episodes else _lerobot_total_episodes(s), default_limit=5)
            out += [f"{s}#{e}" for e in eps]
        else:
            vids = _list_videos(s)
            if episodes:
                vids = [vids[i] for i in parse_episodes(episodes, total=len(vids)) if 0 <= i < len(vids)]
            out += [str(v) for v in vids]
    return out


def _args(prog, extra):
    import argparse
    ap = argparse.ArgumentParser(prog=prog)
    ap.add_argument("--episodes", help="episodes / video indices to use, e.g. '0-4' (default: first 5 of a dataset)")
    ap.add_argument("--cam", default=None,
                    help="camera name for LeRobot datasets (default: auto-pick a fixed camera and list available ones)")
    ap.add_argument("--cams", default=None,
                    help="comma-separated camera names for multi-camera fusion (e.g. 'top,right_wrist'; wrist/hand/ego cams auto-use moving-camera mode)")
    ap.add_argument("--moving-cam", action="store_true",
                    help="moving / wrist / ego-camera mode (skips fixed-camera robot cut-out; verifies DTW-aligned key-moment checkpoints + end view)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--mask-model", help="trained robot cut-out (separate package); default: Grounding DINO + SAM 2.1")
    extra(ap)
    return ap


def _parse_cams(cams_str):
    if not cams_str:
        return []
    return [c.strip() for c in str(cams_str).split(",") if c.strip()]


def _cam_spec(run_spec, cam_idx, cam_name):
    """Resolve (spec, cam) for either a LeRobot run (`dataset#ep`) or comma-separated paired videos (`a.mp4,b.mp4`)."""
    if "," in str(run_spec) and "#" not in str(run_spec):
        parts = [p.strip() for p in str(run_spec).split(",")]
        return parts[cam_idx], None
    return run_spec, cam_name


def _mask(args):
    if not args.mask_model:
        return None
    from .cli import _spot
    return _spot().mask_model(args.mask_model)


def main_teach(argv):
    ap = _args("diffvid teach", lambda ap: (
        ap.add_argument("good", nargs="+", help="good runs: videos, a folder of videos, or a LeRobot dataset"),
        ap.add_argument("--bad", nargs="+", default=None,
                        help="optional known failure runs for contrastive teaching (sharpens detection on subtle faults with 0 LOO false alarms)"),
        ap.add_argument("--out", required=True, help="taught model file, e.g. my_task.teach"),
        ap.add_argument("--objects", action="store_true", help=OBJECTS_HELP),
        ap.add_argument("--tracker", choices=("sam2", "sam3"), default="sam2",
                        help="object segmenter/tracker for --objects (sam2 default, sam3 requires sam3 package + weights)")))
    args = ap.parse_args(argv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)       # the model, its timing profile and report go here
    runs = expand_runs(args.good, args.episodes)
    if len(runs) < 2:
        raise SystemExit(f"teach needs at least 2 good runs (3-5 recommended), got {len(runs)}")
    mm = _mask(args)
    cams = _parse_cams(args.cams)
    if len(cams) >= 2:
        moving_set = {c for c in cams if args.moving_cam or _is_moving_cam_name(c)}
        states_by_cam = {c: [] for c in cams}
        for i, r in enumerate(runs, 1):
            print(f"[{i}/{len(runs)}] {r} (cams: {', '.join(cams)})", flush=True)
            for ci, c in enumerate(cams):
                r_spec, r_cam = _cam_spec(r, ci, c)
                if c in moving_set:
                    states_by_cam[c].append(wrist_state(r_spec, fps=args.fps, cam=r_cam))
                else:
                    states_by_cam[c].append(run_state(r_spec, fps=args.fps, cam=r_cam, mask_model=mm, fine=True))
        bad_by_cam = None
        if args.bad:
            bad_runs = expand_runs(args.bad)
            bad_by_cam = {c: [] for c in cams}
            for i, r in enumerate(bad_runs, 1):
                print(f"[bad {i}/{len(bad_runs)}] {r} (cams: {', '.join(cams)})", flush=True)
                for ci, c in enumerate(cams):
                    r_spec, r_cam = _cam_spec(r, ci, c)
                    if c in moving_set:
                        bad_by_cam[c].append(wrist_state(r_spec, fps=args.fps, cam=r_cam))
                    else:
                        bad_by_cam[c].append(run_state(r_spec, fps=args.fps, cam=r_cam, mask_model=mm, fine=True))
        first_spec = _cam_spec(runs[0], 0, cams[0])[0]
        bundle = teach_multi(states_by_cam, runs=runs, task=task_text(first_spec), bad_states_by_cam=bad_by_cam,
                             moving_cams=moving_set, fps=args.fps)
        bundle["meta"]["fps"] = args.fps
        for c in cams:
            bundle["models"][c]["meta"].update(fps=args.fps, cam=c)
        if len(runs) >= 4:
            print(f"learning the normal speed of every part of the task on primary camera '{cams[0]}' ...", flush=True)
            try:
                ms = {}
                r0_list = [_cam_spec(r, 0, cams[0])[0] for r in runs]
                c0 = _cam_spec(runs[0], 0, cams[0])[1]
                tm = teach_timing(r0_list, args.fps, c0, str(Path(args.out).with_suffix(".profile.npz")), out_milestones=ms)
                bundle["meta"]["timing"] = tm
                if ms:
                    bundle["models"][cams[0]].update(ms)
                    bundle["models"][cams[0]]["meta"]["n_milestones"] = int(len(ms["milestone_bar"]))
                ms_note = f", {len(ms['milestone_bar'])} mid-run milestone(s)" if ms else ""
                print(f"normal active time {min(tm['active']):.1f}-{max(tm['active']):.1f} s{ms_note} (reference {r0_list[0]})")
            except Exception as exc:
                print(f"(timing not learnt: {exc})")
        save(bundle, args.out)
        rep = str(Path(args.out).with_suffix(".teach.html"))
        write_multi_report(bundle, [
            dict(name=f"good run {i}: {r}", claims=[], end_imgs={c: states_by_cam[c][i - 1]["end_img"] for c in cams})
            for i, r in enumerate(runs, 1)
        ], rep)
        print(f"wrote {args.out} (multi-camera: {', '.join(cams)}; teach report: {rep})")
        return 0
    if args.moving_cam or _is_moving_cam_name(args.cam):
        w_states = []
        for i, r in enumerate(runs, 1):
            print(f"[{i}/{len(runs)}] {r} (moving/wrist cam)", flush=True)
            w_states.append(wrist_state(r, fps=args.fps, cam=args.cam))
        w_bad = []
        if args.bad:
            bad_runs = expand_runs(args.bad)
            for i, r in enumerate(bad_runs, 1):
                print(f"[bad {i}/{len(bad_runs)}] {r} (moving/wrist cam)", flush=True)
                w_bad.append(wrist_state(r, fps=args.fps, cam=args.cam))
        model = teach_wrist(w_states, runs=runs, task=task_text(runs[0]), fps=args.fps, bad_states=w_bad)
        model["meta"].update(fps=args.fps, cam=args.cam)
        save(model, args.out)
        rep = str(Path(args.out).with_suffix(".teach.html"))
        write_report(model, [dict(name=f"good run {i}: {r}", claims=[], end_img=s["end_img"])
                             for i, (r, s) in enumerate(zip(runs, w_states), 1)], rep)
        print(f"wrote {args.out} (moving/wrist camera; teach report: {rep})")
        return 0
    states, logs = [], []
    for i, r in enumerate(runs, 1):
        print(f"[{i}/{len(runs)}] {r}", flush=True)
        if args.objects:
            from . import objlog
            fr = load_run(r, fps=args.fps, cam=args.cam)
            states.append(run_state(fr, fps=args.fps, cam=args.cam, mask_model=mm, fine=True, spec=r))
            logs.append(objlog.run_log(fr, states[-1], states[-1]["arm_end"], args.fps, tracker=args.tracker))
        else:
            states.append(run_state(r, fps=args.fps, cam=args.cam, mask_model=mm, fine=True))
    bad_states = []
    if args.bad:
        bad_runs = expand_runs(args.bad)
        for i, r in enumerate(bad_runs, 1):
            print(f"[bad {i}/{len(bad_runs)}] {r}", flush=True)
            bad_states.append(run_state(r, fps=args.fps, cam=args.cam, mask_model=mm, fine=True))
    model = teach(states, runs=runs, task=task_text(runs[0]), bad_states=bad_states)
    saved_cam = args.cam
    if saved_cam is None and "#" in runs[0]:
        from .hub import last_resolved_cam
        saved_cam = last_resolved_cam(runs[0].rsplit("#", 1)[0])
    model["meta"].update(fps=args.fps, cam=saved_cam)
    if args.objects:
        model["meta"]["tracker"] = args.tracker
        model["meta"]["objects"] = objlog.teach_objects(logs, zones=model["zones"])
        print("objects taught: " + ("; ".join(
            f"{p['colour']} from {where([*p['start'], *p['start']])} "
            + ("ends on what stood there at the start" if p["rel"] == "anchor" else
               f"ends at object {p['rel']}" if p["rel"] is not None else
               f"ends in region {p['zone_id'] + 1}" if p.get("zone_id") is not None else
               f"ends within {p['bar']:.2f} of good-run spots")
            for p in model["meta"]["objects"]["objects"]) or "none"), flush=True)
    if len(runs) >= 4:                                              # timing needs a reference + 3 good runs
        print("learning the normal speed of every part of the task ...", flush=True)
        try:
            ms = {}
            tm = teach_timing(runs, args.fps, args.cam, str(Path(args.out).with_suffix(".profile.npz")), out_milestones=ms)
            model["meta"]["timing"] = tm
            if ms:
                model.update(ms)
                model["meta"]["n_milestones"] = int(len(ms["milestone_bar"]))
            ms_note = f", {len(ms['milestone_bar'])} mid-run milestone(s)" if ms else ""
            print(f"normal active time {min(tm['active']):.1f}-{max(tm['active']):.1f} s{ms_note} (reference {runs[0]})")
        except Exception as exc:
            print(f"(timing not learnt: {exc})")
    else:
        print("(timing not learnt: needs at least 4 good runs)")
    save(model, args.out)
    rep = str(Path(args.out).with_suffix(".teach.html"))
    write_report(model, [dict(name=f"good run {i}: {r}", claims=[], end_img=s["end_img"])
                         for i, (r, s) in enumerate(zip(runs, states), 1)], rep)
    prof_note = f"timing: {model['meta']['timing']['profile']} (keep alongside .teach); " if model["meta"].get("timing") else ""
    print(f"wrote {args.out}  ({prof_note}teach report: {rep})")
    return 0


def main_update(argv):
    ap = _args("diffvid update", lambda ap: (
        ap.add_argument("model", help="existing .teach file written by 'diffvid teach'"),
        ap.add_argument("--add-good", nargs="+", default=None,
                        help="new good run(s) to absorb (eliminates false alarms / adapts to new variation)"),
        ap.add_argument("--add-bad", nargs="+", default=None,
                        help="new known failure run(s) to lock onto via contrastive learning"),
        ap.add_argument("--out", default=None,
                        help="output .teach file (default: overwrite the input .teach file in place)")))
    args = ap.parse_args(argv)
    if not args.add_good and not args.add_bad:
        raise SystemExit("update needs --add-good and/or --add-bad")
    model = load(args.model)
    fps = model["meta"].get("fps", args.fps)
    if model.get("multi_cam"):
        cams = _parse_cams(args.cams) or list(model["cams"])
        runs = expand_runs(args.runs, args.episodes)
        mm = _mask(args)
        out = Path(args.out)
        results, ref_frames = [], {}
        tm, tref = model["meta"].get("timing"), None
        if tm:
            from . import profile
            from .core import check_floor, compare, fingerprints
            try:
                c0 = _cam_spec(runs[0], 0, cams[0])[1] if runs else cams[0]
                fa_t = load_run(tm["ref"], fps=fps, cam=c0)
                pp = Path(args.model).with_name(tm["profile"])
                tref = (fa_t, fingerprints(fa_t), profile.load(pp) if pp.exists() else None)
            except Exception as exc:
                print(f"(timing check off: {exc})", flush=True)
        for i, r in enumerate(runs, 1):
            states_by_cam, frames_by_cam = {}, {}
            try:
                for ci, c in enumerate(cams):
                    r_spec, r_cam = _cam_spec(r, ci, c)
                    fb = load_run(r_spec, fps=fps, cam=r_cam)
                    frames_by_cam[c] = fb
                    if model["models"][c]["meta"].get("moving_cam"):
                        states_by_cam[c] = wrist_state(fb, fps=fps, cam=r_cam)
                    else:
                        states_by_cam[c] = run_state(fb, fps=fps, cam=r_cam, mask_model=mm, fine=args.small_parts,
                                                     spec=r_spec, align_model=model["models"][c])
                claims = check_multi(model, states_by_cam, small_parts=args.small_parts,
                                     ignore_distractors=args.ignore_distractors)
                info = ""
                if tref and cams[0] in frames_by_cam:
                    fa_t, A_fp, _ = tref
                    B_fp = fingerprints(frames_by_cam[cams[0]])
                    res = compare(A_fp, B_fp, fps=fps, fp="global", alike=tm.get("alike"), spatial=False)
                    act = (res["trim_b"][1] - res["trim_b"][0]) / fps
                    lo, hi = min(tm["active"]), max(tm["active"])
                    slow_bar, fast_bar = tm.get("slow_bar", hi), tm.get("fast_bar", lo)
                    info = f"active {act:.1f} s (good runs {lo:.1f}-{hi:.1f} s)"
                    floor_items = check_floor(res, tm) if act > slow_bar else []
                    if act > slow_bar:
                        if act >= max(slow_bar * 1.35, hi * 1.75) or (act >= hi * 1.5 and floor_items):
                            claims.append(dict(kind="TIMEOUT", cam=cams[0], box=None,
                                               text=f"[{cams[0]}] active {act:.1f} s: stalled/timed out ({act / max(hi, 1e-6):.2f}x slowest good run {hi:.1f} s)",
                                               evidence=f"good runs {lo:.1f}-{hi:.1f} s, bar {slow_bar:.1f} s"))
                        else:
                            claims.append(dict(kind="SLOWER", cam=cams[0], box=None,
                                               text=f"[{cams[0]}] active {act:.1f} s: slower than every good run ({lo:.1f}-{hi:.1f} s)",
                                               evidence=f"bar {slow_bar:.1f} s, learnt leave-one-out"))
                    elif act < fast_bar:
                        claims.append(dict(kind="FASTER", cam=cams[0], box=None,
                                           text=f"[{cams[0]}] active {act:.1f} s: faster than every good run ({lo:.1f}-{hi:.1f} s)",
                                           evidence=f"bar {fast_bar:.1f} s, learnt leave-one-out"))
                    for mc in _check_milestones(model["models"][cams[0]], B_fp, res["trim_b"], fps=fps):
                        mc["cam"] = cams[0]
                        mc["text"] = f"[{cams[0]}] {mc['text']}"
                        claims.append(mc)
                for cl in claims:
                    cl["type"] = "failure" if cl["kind"] in END_KINDS else "difference"
                fails = [cl for cl in claims if cl["type"] == "failure"]
                print(f"[{i}/{len(runs)}] {r}: " + (f"FAIL ({len(fails)})" if fails else "PASS")
                      + (f", {len(claims) - len(fails)} difference(s)" if len(claims) > len(fails) else "")
                      + (f" | {info}" if info else ""), flush=True)
                for cl in sorted(claims, key=lambda x: x["type"] != "failure"):
                    print(f"    {cl['kind']:10s} {cl['text']}  [{cl['evidence']}]")
                hrefs = {}
                for ci, c in enumerate(cams):
                    try:
                        sub_m = model["models"][c]
                        ref_r = pick_ref(sub_m, states_by_cam[c])
                        ref_spec, ref_cam = _cam_spec(ref_r, ci, c)
                        rk = (c, ref_spec)
                        if rk not in ref_frames:
                            ref_frames[rk] = load_run(ref_spec, fps=fps, cam=ref_cam)
                        c_end = [cl for cl in claims if cl.get("cam") == c and (cl["kind"] in END_KINDS or cl["kind"] == "ALREADY DONE")]
                        vid = out.with_name(f"{out.stem}_{i:02d}_{_slug(r)}_{_slug(c)}.html")
                        write_video_report(sub_m, ref_r, r, ref_frames[rk], frames_by_cam[c], c_end, vid, fps=fps,
                                           ref_note=f"{c} view")
                        hrefs[c] = vid.name
                    except Exception as vexc:
                        print(f"    (no video report for {c}: {vexc})", flush=True)
                results.append(dict(name=r, claims=claims, end_imgs={c: states_by_cam[c]["end_img"] for c in cams}, hrefs=hrefs))
            except Exception as exc:
                results.append(dict(name=r, claims=[dict(kind="ERROR", type="error", text=str(exc), box=[0, 0, 0, 0], evidence="")], end_imgs={}))
                print(f"[{i}/{len(runs)}] {r}: ERROR {exc}", flush=True)
        write_multi_report(model, results, out)
        failed = lambda x: any(c.get("type") in ("failure", "error") for c in x["claims"])
        if args.json:
            Path(args.json).write_text(json.dumps([dict(run=x["name"], failed=failed(x), claims=x["claims"]) for x in results], indent=1), encoding="utf-8")
        n_bad = sum(1 for x in results if failed(x))
        n_diff = sum(1 for x in results if x["claims"] and not failed(x))
        n_ok = len(results) - n_bad - n_diff
        print(f"checked {len(results)} run(s) across {len(cams)} cameras: {n_ok} passed, {n_diff} passed with differences, {n_bad} failed - report {out}")
        return 1 if n_bad else 0
    cam = args.cam if args.cam is not None else model["meta"].get("cam")
    if model["meta"].get("moving_cam"):
        runs = expand_runs(args.runs, args.episodes)
        out, single = Path(args.out), len(runs) == 1
        results, ref_frames = [], {}
        ref0 = model["meta"]["runs"][0] if model["meta"].get("runs") else None
        for i, r in enumerate(runs, 1):
            try:
                fb = load_run(r, fps=fps, cam=cam)
                ws = wrist_state(fb, fps=fps, cam=cam)
                claims = check_wrist(model, ws)
                for cl in claims:
                    cl["type"] = "failure" if cl["kind"] in END_KINDS else "difference"
                fails = [cl for cl in claims if cl["type"] == "failure"]
                print(f"[{i}/{len(runs)}] {r}: " + (f"FAIL ({len(fails)})" if fails else "PASS"), flush=True)
                for cl in claims:
                    print(f"    {cl['kind']:10s} {cl['text']}  [{cl['evidence']}]")
                href = None
                if ref0 is not None:
                    try:
                        if ref0 not in ref_frames:
                            ref_frames[ref0] = load_run(ref0, fps=fps, cam=cam)
                        vid = out if single else out.with_name(f"{out.stem}_{i:02d}_{_slug(r)}.html")
                        write_video_report(model, ref0, r, ref_frames[ref0], fb, claims, vid, fps=fps, ref_note="wrist/moving camera")
                        href = vid.name
                    except Exception:
                        pass
                results.append(dict(name=r, claims=claims, end_img=ws["end_img"], href=href))
            except Exception as exc:
                results.append(dict(name=r, claims=[dict(kind="ERROR", type="error", text=str(exc), box=[0, 0, 0, 0], evidence="")], end_img=None))
                print(f"[{i}/{len(runs)}] {r}: ERROR {exc}", flush=True)
        if not single or not results[0].get("href"):
            write_report(model, results, out)
        failed = lambda x: any(c.get("type") in ("failure", "error") for c in x["claims"])
        if args.json:
            Path(args.json).write_text(json.dumps([dict(run=x["name"], failed=failed(x), claims=x["claims"]) for x in results], indent=1), encoding="utf-8")
        n_bad = sum(1 for x in results if failed(x))
        print(f"checked {len(results)} run(s) (moving/wrist cam): {len(results) - n_bad} passed, {n_bad} failed - report {out}")
        return 1 if n_bad else 0
    mm = _mask(args)
    add_good_states, add_good_runs = [], []
    if args.add_good:
        add_good_runs = expand_runs(args.add_good, args.episodes)
        for i, r in enumerate(add_good_runs, 1):
            print(f"[+good {i}/{len(add_good_runs)}] {r}", flush=True)
            add_good_states.append(run_state(r, fps=fps, cam=cam, mask_model=mm, fine=False, spec=r, align_model=model))
    add_bad_states = []
    if args.add_bad:
        add_bad_runs = expand_runs(args.add_bad)
        for i, r in enumerate(add_bad_runs, 1):
            print(f"[+bad {i}/{len(add_bad_runs)}] {r}", flush=True)
            add_bad_states.append(run_state(r, fps=fps, cam=cam, mask_model=mm, fine=False, spec=r, align_model=model))
    updated = update_model(model, add_good=add_good_states, add_bad=add_bad_states, add_good_runs=add_good_runs)
    out_path = args.out or args.model
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    save(updated, out_path)
    print(f"wrote {out_path} ({updated['meta']['n_runs']} good runs"
          + (f", {updated['meta']['n_contrastive']} contrastive detector(s)" if updated["meta"].get("n_contrastive") else "")
          + ")")
    return 0


def main_check(argv):
    ap = _args("diffvid check", lambda ap: (
        ap.add_argument("model", help="file written by 'diffvid teach'"),
        ap.add_argument("runs", nargs="+", help="runs to check: videos, a folder of videos, or a LeRobot dataset"),
        ap.add_argument("--out", default="check.html",
                        help="HTML report: the video report for one run; a summary linking one video report per run for several"),
        ap.add_argument("--json", help="also write the claims as JSON"),
        ap.add_argument("--small-parts", action="store_true", help="also look for thin or small things (screws); noisier on cluttered scenes"),
        ap.add_argument("--ignore-distractors", action="store_true", help="ignore unchanged start-frame tabletop distractors that do not match demo task objects"),
        ap.add_argument("--objects", action="store_true", help=OBJECTS_HELP + " (the model must be taught with --objects)"),
        ap.add_argument("--tracker", choices=("sam2", "sam3"), default=None,
                        help="object tracker override for --objects (defaults to the tracker used in teach)")))
    args = ap.parse_args(argv)
    for f in (args.out, args.json):
        if f:
            Path(f).parent.mkdir(parents=True, exist_ok=True)
    model = load(args.model)
    fps = model["meta"].get("fps", args.fps)
    if model.get("multi_cam"):
        cams = _parse_cams(args.cams) or list(model["cams"])
        runs = expand_runs(args.runs, args.episodes)
        mm = _mask(args)
        out = Path(args.out)
        results, ref_frames = [], {}
        tm, tref = model["meta"].get("timing"), None
        if tm:
            from . import profile
            from .core import check_floor, compare, fingerprints
            try:
                c0 = _cam_spec(runs[0], 0, cams[0])[1] if runs else cams[0]
                fa_t = load_run(tm["ref"], fps=fps, cam=c0)
                pp = Path(args.model).with_name(tm["profile"])
                tref = (fa_t, fingerprints(fa_t), profile.load(pp) if pp.exists() else None)
            except Exception as exc:
                print(f"(timing check off: {exc})", flush=True)
        for i, r in enumerate(runs, 1):
            states_by_cam, frames_by_cam = {}, {}
            try:
                for ci, c in enumerate(cams):
                    r_spec, r_cam = _cam_spec(r, ci, c)
                    fb = load_run(r_spec, fps=fps, cam=r_cam)
                    frames_by_cam[c] = fb
                    if model["models"][c]["meta"].get("moving_cam"):
                        states_by_cam[c] = wrist_state(fb, fps=fps, cam=r_cam)
                    else:
                        states_by_cam[c] = run_state(fb, fps=fps, cam=r_cam, mask_model=mm, fine=args.small_parts,
                                                     spec=r_spec, align_model=model["models"][c])
                claims = check_multi(model, states_by_cam, small_parts=args.small_parts,
                                     ignore_distractors=args.ignore_distractors)
                info = ""
                if tref and cams[0] in frames_by_cam:
                    fa_t, A_fp, _ = tref
                    B_fp = fingerprints(frames_by_cam[cams[0]])
                    res = compare(A_fp, B_fp, fps=fps, fp="global", alike=tm.get("alike"), spatial=False)
                    act = (res["trim_b"][1] - res["trim_b"][0]) / fps
                    lo, hi = min(tm["active"]), max(tm["active"])
                    slow_bar, fast_bar = tm.get("slow_bar", hi), tm.get("fast_bar", lo)
                    info = f"active {act:.1f} s (good runs {lo:.1f}-{hi:.1f} s)"
                    floor_items = check_floor(res, tm) if act > slow_bar else []
                    if act > slow_bar:
                        if act >= max(slow_bar * 1.35, hi * 1.75) or (act >= hi * 1.5 and floor_items):
                            claims.append(dict(kind="TIMEOUT", cam=cams[0], box=None,
                                               text=f"[{cams[0]}] active {act:.1f} s: stalled/timed out ({act / max(hi, 1e-6):.2f}x slowest good run {hi:.1f} s)",
                                               evidence=f"good runs {lo:.1f}-{hi:.1f} s, bar {slow_bar:.1f} s"))
                        else:
                            claims.append(dict(kind="SLOWER", cam=cams[0], box=None,
                                               text=f"[{cams[0]}] active {act:.1f} s: slower than every good run ({lo:.1f}-{hi:.1f} s)",
                                               evidence=f"bar {slow_bar:.1f} s, learnt leave-one-out"))
                    elif act < fast_bar:
                        claims.append(dict(kind="FASTER", cam=cams[0], box=None,
                                           text=f"[{cams[0]}] active {act:.1f} s: faster than every good run ({lo:.1f}-{hi:.1f} s)",
                                           evidence=f"bar {fast_bar:.1f} s, learnt leave-one-out"))
                    for mc in _check_milestones(model["models"][cams[0]], B_fp, res["trim_b"], fps=fps):
                        mc["cam"] = cams[0]
                        mc["text"] = f"[{cams[0]}] {mc['text']}"
                        claims.append(mc)
                for cl in claims:
                    cl["type"] = "failure" if cl["kind"] in END_KINDS else "difference"
                fails = [cl for cl in claims if cl["type"] == "failure"]
                print(f"[{i}/{len(runs)}] {r}: " + (f"FAIL ({len(fails)})" if fails else "PASS")
                      + (f", {len(claims) - len(fails)} difference(s)" if len(claims) > len(fails) else "")
                      + (f" | {info}" if info else ""), flush=True)
                for cl in sorted(claims, key=lambda x: x["type"] != "failure"):
                    print(f"    {cl['kind']:10s} {cl['text']}  [{cl['evidence']}]")
                hrefs = {}
                for ci, c in enumerate(cams):
                    try:
                        sub_m = model["models"][c]
                        ref_r = pick_ref(sub_m, states_by_cam[c])
                        ref_spec, ref_cam = _cam_spec(ref_r, ci, c)
                        rk = (c, ref_spec)
                        if rk not in ref_frames:
                            ref_frames[rk] = load_run(ref_spec, fps=fps, cam=ref_cam)
                        c_end = [cl for cl in claims if cl.get("cam") == c and (cl["kind"] in END_KINDS or cl["kind"] == "ALREADY DONE")]
                        vid = out.with_name(f"{out.stem}_{i:02d}_{_slug(r)}_{_slug(c)}.html")
                        write_video_report(sub_m, ref_r, r, ref_frames[rk], frames_by_cam[c], c_end, vid, fps=fps,
                                           ref_note=f"{c} view")
                        hrefs[c] = vid.name
                    except Exception as vexc:
                        print(f"    (no video report for {c}: {vexc})", flush=True)
                results.append(dict(name=r, claims=claims, end_imgs={c: states_by_cam[c]["end_img"] for c in cams}, hrefs=hrefs))
            except Exception as exc:
                results.append(dict(name=r, claims=[dict(kind="ERROR", type="error", text=str(exc), box=[0, 0, 0, 0], evidence="")], end_imgs={}))
                print(f"[{i}/{len(runs)}] {r}: ERROR {exc}", flush=True)
        write_multi_report(model, results, out)
        failed = lambda x: any(c.get("type") in ("failure", "error") for c in x["claims"])
        if args.json:
            Path(args.json).write_text(json.dumps([dict(run=x["name"], failed=failed(x), claims=x["claims"]) for x in results], indent=1), encoding="utf-8")
        n_bad = sum(1 for x in results if failed(x))
        n_diff = sum(1 for x in results if x["claims"] and not failed(x))
        n_ok = len(results) - n_bad - n_diff
        print(f"checked {len(results)} run(s) across {len(cams)} cameras: {n_ok} passed, {n_diff} passed with differences, {n_bad} failed - report {out}")
        return 1 if n_bad else 0
    cam = args.cam if args.cam is not None else model["meta"].get("cam")
    if model["meta"].get("moving_cam"):
        runs = expand_runs(args.runs, args.episodes)
        out, single = Path(args.out), len(runs) == 1
        results, ref_frames = [], {}
        ref0 = model["meta"]["runs"][0] if model["meta"].get("runs") else None
        for i, r in enumerate(runs, 1):
            try:
                fb = load_run(r, fps=fps, cam=cam)
                ws = wrist_state(fb, fps=fps, cam=cam)
                claims = check_wrist(model, ws)
                for cl in claims:
                    cl["type"] = "failure" if cl["kind"] in END_KINDS else "difference"
                fails = [cl for cl in claims if cl["type"] == "failure"]
                print(f"[{i}/{len(runs)}] {r}: " + (f"FAIL ({len(fails)})" if fails else "PASS"), flush=True)
                for cl in claims:
                    print(f"    {cl['kind']:10s} {cl['text']}  [{cl['evidence']}]")
                href = None
                if ref0 is not None:
                    try:
                        if ref0 not in ref_frames:
                            ref_frames[ref0] = load_run(ref0, fps=fps, cam=cam)
                        vid = out if single else out.with_name(f"{out.stem}_{i:02d}_{_slug(r)}.html")
                        write_video_report(model, ref0, r, ref_frames[ref0], fb, claims, vid, fps=fps, ref_note="wrist/moving camera")
                        href = vid.name
                    except Exception:
                        pass
                results.append(dict(name=r, claims=claims, end_img=ws["end_img"], href=href))
            except Exception as exc:
                results.append(dict(name=r, claims=[dict(kind="ERROR", type="error", text=str(exc), box=[0, 0, 0, 0], evidence="")], end_img=None))
                print(f"[{i}/{len(runs)}] {r}: ERROR {exc}", flush=True)
        if not single or not results[0].get("href"):
            write_report(model, results, out)
        failed = lambda x: any(c.get("type") in ("failure", "error") for c in x["claims"])
        if args.json:
            Path(args.json).write_text(json.dumps([dict(run=x["name"], failed=failed(x), claims=x["claims"]) for x in results], indent=1), encoding="utf-8")
        n_bad = sum(1 for x in results if failed(x))
        print(f"checked {len(results)} run(s) (moving/wrist cam): {len(results) - n_bad} passed, {n_bad} failed - report {out}")
        return 1 if n_bad else 0
    if args.objects and not model["meta"].get("objects"):
        print(f"note: --objects ignored because {args.model} was taught without --objects; "
              "re-run 'diffvid teach ... --objects' first to enable SAM 2.1 tracking.", flush=True)
    runs = expand_runs(args.runs, args.episodes)
    mm = _mask(args)
    out, single = Path(args.out), len(runs) == 1
    results, ref_frames = [], {}
    tm, tref = model["meta"].get("timing"), None
    if tm:                                                          # learnt timing + mid-run profile (see teach)
        from . import profile
        from .core import check_floor, compare, fingerprints
        try:
            fa_t = load_run(tm["ref"], fps=fps, cam=cam)
            pp = Path(args.model).with_name(tm["profile"])
            if not pp.exists():
                print(f"(note: timing profile {pp.name} not found next to {Path(args.model).name}; "
                      "mid-run UNUSUAL checks disabled)", flush=True)
            tref = (fa_t, fingerprints(fa_t), profile.load(pp) if pp.exists() else None)
        except Exception as exc:
            print(f"(timing check off: timing reference {tm['ref']} could not be loaded: {exc})", flush=True)
    for i, r in enumerate(runs, 1):
        res = floor_items = obj_info = None
        notes = []
        try:
            fb = load_run(r, fps=fps, cam=cam)
            s = run_state(fb, fps=fps, cam=cam, mask_model=mm, fine=args.small_parts, spec=r, align_model=model)
            claims = check(model, s, small_parts=args.small_parts, ignore_distractors=args.ignore_distractors)
            info = ""
            if tref:
                fa_t, A_fp, prof = tref
                B_fp = fingerprints(fb)
                res = compare(A_fp, B_fp, fps=fps, fp="global", alike=tm.get("alike"), spatial=False)
                # res["items"] (MORE TIME / LESS TIME / SKIPPED / ENDS EARLY against the timing reference) stay in the
                # video report and are printed as information; only what is learnt from all good runs becomes a claim.
                act = (res["trim_b"][1] - res["trim_b"][0]) / fps
                lo, hi = min(tm["active"]), max(tm["active"])
                slow_bar, fast_bar = tm.get("slow_bar", hi), tm.get("fast_bar", lo)
                info = f"active {act:.1f} s (good runs {lo:.1f}-{hi:.1f} s)"
                # A part can only be "slow" when the whole run is slower than good runs allow; inside a normal-length
                # run a stretched part is a different order or the alignment, not slowness.
                floor_items = check_floor(res, tm) if act > slow_bar else []
                if act > slow_bar:
                    if act >= max(slow_bar * 1.35, hi * 1.75) or (act >= hi * 1.5 and floor_items):
                        claims.append(dict(kind="TIMEOUT", box=None, text=f"active {act:.1f} s: stalled/timed out ({act / max(hi, 1e-6):.2f}x slowest good run {hi:.1f} s)",
                                           evidence=f"good runs {lo:.1f}-{hi:.1f} s, bar {slow_bar:.1f} s"))
                    else:
                        claims.append(dict(kind="SLOWER", box=None, text=f"active {act:.1f} s: slower than every good run "
                                           f"({lo:.1f}-{hi:.1f} s)", evidence=f"bar {slow_bar:.1f} s, learnt leave-one-out"))
                elif act < fast_bar:
                    claims.append(dict(kind="FASTER", box=None, text=f"active {act:.1f} s: faster than every good run "
                                       f"({lo:.1f}-{hi:.1f} s)", evidence=f"bar {fast_bar:.1f} s, learnt leave-one-out"))
                claims += _check_milestones(model, B_fp, res["trim_b"], fps=fps)
                # Before B first looks like the reference as well as good runs do, its frames do not line up yet.
                ok = np.flatnonzero(np.array(res["cost"]) < tm.get("alike", np.inf))
                b_start = res["path"][ok[0]][1] if len(ok) else 0
                if b_start > 0:
                    info += f"; B's first {b_start / fps:.1f} s do not line up with the reference (left out)"
                if prof is not None:
                    res["spatial"] = profile.check(prof, A_fp, B_fp, res)
                    sp = res["spatial"]["items"]
                    unusual = group_unusual([x for x in sp if x["kind"] == "UNUSUAL" and x["b"][1] >= b_start
                                              and in_workspace(model, x["box"])])
                    for c in claims:                # an end-state claim takes the time its spot first looked unusual
                        g = next((g for g in unusual if c["kind"] in ("UNEXPECTED", "WRONG TARGET", "WRONG STATE", "WRONG SPOT")
                                  and _touch(g["box"], c["box"])), None)
                        if g:
                            c["from_b"] = int(g["b"][0])
                            c["text"] += f" (unusual here from B {(g['b'][0] + res['trim_b'][0]) / fps:.1f} s)"
                            unusual.remove(g)
                    sb = res["trim_b"][0]
                    ch = _changed(s)
                    for g in unusual:                  # name every separate moment, not one long misleading range
                        t = lambda f: f"{(f + sb) / fps:.1f}"
                        when = ", ".join(t(a) if a == b else f"{t(a)}-{t(b)}" for a, b in g["spans"])
                        g["info"] = not lasting(ch, g["box"])
                        g["detail"] = (f"unusual at B {when} s ({where(g['box'])}): up to {g['score']:.1f}x what "
                                       f"normal runs reach there" + ("; no lasting grid change detected afterwards" if g["info"] else ""))
                    res["spatial_items"] = unusual + [x for x in sp if x["kind"] != "UNUSUAL"]
                shown, _ = R.summary(res, 1.0, floor_items)
                claims += [dict(kind=it["kind"], text=it["text"], box=it.get("box"), evidence="learnt from the good runs")
                           for it in shown if it["kind"] in ("SLOW STEP", "UNUSUAL") and not it.get("info")]
                notes = [dict(kind=it["kind"], text=it["text"], box=it.get("box"), type="info", evidence="no lasting change")
                         for it in shown if it["kind"] == "UNUSUAL" and it.get("info")]
                timing_info = [it for it in shown if it["kind"] in ("MORE TIME", "LESS TIME", "SKIPPED", "ENDS EARLY")]
            if args.objects and model["meta"].get("objects"):        # what happened to every object (SAM 2.1 / SAM 3)
                from . import objlog
                trk = args.tracker or model["meta"].get("tracker", "sam2")
                zones = model["zones"].astype(bool)
                zone_fail_kinds = ("INCOMPLETE", "WRONG TARGET", "WRONG LAYOUT", "WRONG STATE", "WRONG SPOT", "SPOT EMPTY")
                zone_failed = {z for z in range(len(zones)) if any(
                    c.get("box") and objlog._in_zone(c["box"], zones[z], dilate=1)
                    for c in claims if c["kind"] in zone_fail_kinds
                )}
                log = objlog.run_log(fb, s, s["arm_end"], fps, tracker=trk)
                oc = objlog.check_objects(model["meta"]["objects"], log, zones=zones, zone_failed=zone_failed)
                obj_info = objlog.summary(log)
                for c in oc:
                    if c.get("frame") is not None:                   # shown from that moment in the video report
                        c["from_b"] = max(0, c["frame"] - (res["trim_b"][0] if res else 0))
                claims += oc
            for c in claims:
                c["type"] = "failure" if c["kind"] in END_KINDS else "difference"
            fails = [c for c in claims if c["type"] == "failure"]
            print(f"[{i}/{len(runs)}] {r}: " + (f"FAIL ({len(fails)})" if fails else "PASS")
                  + (f", {len(claims) - len(fails)} difference(s)" if len(claims) > len(fails) else "")
                  + (f" | {info}" if info else ""), flush=True)
            for c in sorted(claims, key=lambda c: c["type"] != "failure"):
                print(f"    {c['kind']:10s} {c['text']}  [{c['evidence']}]")
            for it in (notes if tref else []):
                print(f"    info {it['kind']:10s} {it['text']}")
            for it in (timing_info if tref else []):
                print(f"    info {it['kind']:10s} {it['text']}  [against the timing reference, one good run]")
        except Exception as exc:                                    # one bad video must not stop the batch
            results.append(dict(name=r, claims=[dict(kind="ERROR", type="error", text=str(exc), box=[0, 0, 0, 0],
                                                     evidence="")], end_img=None))
            print(f"[{i}/{len(runs)}] {r}: ERROR {exc}", flush=True)
            continue
        href, ref = None, (tm["ref"] if tref else pick_ref(model, s))
        try:                                                        # the video report needs the good run's video
            vid = out if single else out.with_name(f"{out.stem}_{i:02d}_{_slug(r)}.html")
            end_claims = [c for c in claims if c["kind"] in END_KINDS or c["kind"] == "ALREADY DONE"]
            if tref:
                write_video_report(model, ref, r, tref[0], fb, end_claims, vid, fps=fps, res=res,
                                   floor_items=floor_items, ref_note=f"timing reference; {info}")
            else:
                if ref not in ref_frames:
                    ref_frames = {ref: load_run(ref, fps=fps, cam=cam)}     # keep one reference video in memory
                write_video_report(model, ref, r, ref_frames[ref], fb, end_claims, vid, fps=fps)
            href = vid.name
        except Exception as exc:
            print(f"    (no video report: good run {ref} could not be loaded: {exc})", flush=True)
        results.append(dict(name=r, claims=claims, notes=notes, end_img=s["end_img"], href=href, objects=obj_info))
    if not single or not results[0].get("href"):
        write_report(model, results, out)                          # summary page (or the picture-only fallback)
    failed = lambda r: any(c.get("type") in ("failure", "error") for c in r["claims"])
    if args.json:
        Path(args.json).write_text(json.dumps([dict(run=r["name"], failed=failed(r), claims=r["claims"] + r.get("notes", []),
                                                    **({"objects": r["objects"]} if r.get("objects") else {}))
                                               for r in results], indent=1), encoding="utf-8")
    n_bad = sum(1 for r in results if failed(r))
    n_diff = sum(1 for r in results if r["claims"] and not failed(r))
    n_ok = len(results) - n_bad - n_diff
    print(f"checked {len(results)} run(s): {n_ok} passed, {n_diff} passed with differences, {n_bad} failed - report {out}")
    obj_active = bool(args.objects and model["meta"].get("objects"))
    has_unusual_pass = any((not failed(r)) and r.get("notes") for r in results)
    if not obj_active and (has_unusual_pass or (not model["meta"].get("zones") and n_bad < len(results))):
        print("hint: some passing runs had transient mid-run differences (or the task has 0 fixed regions). "
              "If a real failure was missed (e.g. a dropped or low-contrast object), inspect the HTML report "
              "or re-run both 'teach' and 'check' with --objects (or try --small-parts).")
    return 1 if n_bad else 0


def task_text(spec):
    """The LeRobot task sentence of a run, if its dataset has one (meta/tasks.jsonl or tasks.parquet)."""
    p = Path(str(spec).split("#")[0]).resolve()
    for root in [p] + list(p.parents)[:5]:
        f = root / "meta" / "tasks.jsonl"
        if f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8").splitlines()[0]).get("task", "")
            except (ValueError, IndexError):
                return ""
    return ""
