"""Stage 1: robot masks and robot-free start / end plates per video."""
import cv2
import numpy as np

from .config import HALO_FRAC, ROBOT_LEFT_CHECK, SCENE_PIECE_SAME
from .models import _gdino, _sam2


def _sample_indices(n):
    """9 frames: 4 across opening 34% (for start_plate) + 5 across closing 28% (for end_plate)."""
    if n <= 9:
        return np.arange(n, dtype=int)
    h1 = [0, max(1, int(0.08 * (n - 1))), max(1, int(0.20 * (n - 1))), max(1, int(0.34 * (n - 1)))]
    h2 = [int(0.72 * (n - 1)), int(0.82 * (n - 1)), int(0.90 * (n - 1)),
          max(0, n - 4), n - 1]
    return np.array(sorted(set(h1 + h2)), dtype=int)


def _still_mask(frames, idx):
    """Per sampled frame: (H, W) bool True where pixels are locally still (prevents motion-blur ghosts).

    Smooth illumination shifts (moving cast shadows, auto-exposure steps) vary slowly in space without
    changing local high-pass structure or chromaticity, so they stay marked still instead of punching
    jagged splice holes across bare surfaces.
    """
    n, h, w = frames.shape[:3]
    if n <= 1:
        return np.ones((len(idx), h, w), dtype=bool)
    # Run at half resolution when frame is >= 200px (sigma=0.024*min(h,w) + 7x7 box blur are inherently low-res)
    scale = 0.5 if min(h, w) >= 200 else 1.0
    sh, sw = (max(32, int(round(h * scale))), max(32, int(round(w * scale)))) if scale < 1.0 else (h, w)
    sigma = max(2.0, 0.024 * min(sh, sw))
    k_box = 5 if scale < 1.0 else 7

    # Cache per-frame (rgb, high-pass, ab) across adjacent keyframes so shared neighbors are computed once
    cache = {}
    def _prep(fi):
        if fi not in cache:
            im = cv2.resize(frames[fi], (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else frames[fi]
            f = im.astype(np.float32)
            f_hp = f - cv2.GaussianBlur(f, (0, 0), sigmaX=sigma)
            f_ab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 1:].astype(np.float32)
            cache[fi] = (f, f_hp, f_ab)
        return cache[fi]

    out = []
    for k in idx:
        f, f_hp, f_ab = _prep(int(k))
        d_raw = np.zeros((sh, sw), np.float32)
        d_hp = np.zeros((sh, sw), np.float32)
        d_ab = np.zeros((sh, sw), np.float32)
        for nb in ([int(k) - 1] if k > 0 else []) + ([int(k) + 1] if k < n - 1 else []):
            fn, fn_hp, fn_ab = _prep(nb)
            d_raw = np.maximum(d_raw, np.abs(f - fn).mean(-1))
            d_hp = np.maximum(d_hp, np.abs(f_hp - fn_hp).mean(-1))
            dab = f_ab - fn_ab
            d_ab = np.maximum(d_ab, np.sqrt(dab[..., 0] ** 2 + dab[..., 1] ** 2))
        d_raw = cv2.blur(d_raw, (k_box, k_box))
        d_hp = cv2.blur(d_hp, (k_box, k_box))
        d_ab = cv2.blur(d_ab, (k_box, k_box))
        still_s = ~((d_raw >= 7.5) & ((d_hp >= 7.5) | (d_ab >= 7.5)))
        if scale < 1.0:
            still_s = cv2.resize(still_s.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        out.append(still_s)
    return np.stack(out)


def _frame_motion_envelope(frames):
    """Exposure-invariant per-pixel high-percentile frame-to-frame motion across the video."""
    n = len(frames)
    step = max(1, n // 35)
    sub_u8 = frames[::step]
    if len(sub_u8) < 2:
        return np.zeros(frames.shape[1:3], np.float32)
    try:
        import torch
        if torch.cuda.is_available():
            t = torch.as_tensor(np.ascontiguousarray(sub_u8), device="cuda", dtype=torch.float16)
            df = t[1:] - t[:-1]
            df = df - df[:, ::4, ::4].flatten(1, 2).median(dim=1).values[:, None, None, :]
            mag = df.abs().mean(dim=-1)
            k = min(mag.shape[0], max(1, int(round(0.92 * (mag.shape[0] - 1))) + 1))
            return torch.kthvalue(mag, k, dim=0).values.float().cpu().numpy()
    except Exception:
        pass
    sub = sub_u8.astype(np.float32)
    df = np.diff(sub, axis=0)
    df -= np.median(df[:, ::4, ::4], axis=(1, 2), keepdims=True)
    mag = np.abs(df).mean(-1)
    k = min(len(mag) - 1, int(round(0.92 * (len(mag) - 1))))
    return np.partition(mag, k, axis=0)[k]


def _scene_like_frame0(m, img, f0, m0):
    """True if SAM mask piece m mostly lies where frame 0 had no robot and still looks like frame 0 there: a static
    thing SAM added to the robot (the tray holding the placed cube), not a robot part. Unmasking such pixels is
    harmless (they look like the scene), while masking them hid the placed cube in the end plate."""
    judge = m & ~m0
    n = int(judge.sum())
    if n < 50 or n < 0.5 * m.sum():
        return False
    same = np.abs(img.astype(np.int16) - f0)[judge].max(-1) < 18
    return float(same.mean()) >= SCENE_PIECE_SAME


def _guard_robot_dropouts(masks, raw_masks, frames, idx):
    """Guard against single-frame Grounding DINO dropouts WITHOUT throwing away frames where the robot
    cleanly retracted off-screen (e.g. vifailback end frames with zero arm in view).
    Marks a low-coverage frame `i` (`cov < 0.015`) as a dropout (`masks[i] = True`) ONLY if:
      (a) it is sandwiched between two frames that both clearly contain the robot, OR
      (b) inside the nearest robot frame's un-dilated core, frame `i` still looks like that robot
          (mean |diff| < 20 after cancelling global exposure shift) — meaning the arm stayed on screen.
    Off by default (ROBOT_LEFT_CHECK): the arm moves between sampled frames, so (b) often calls a missed arm
    'gone' and pastes it into the plate (tray good runs flagged 3 -> 6 of 8). The default is the plain rule: in a video
    where the robot is usually seen, a frame with almost no robot is a detector dropout."""
    masks = masks.copy()
    covs = masks.reshape(len(masks), -1).mean(1)
    if not ROBOT_LEFT_CHECK:
        if covs.max() >= 0.05 and np.median(covs) >= 0.03:
            masks[covs < 0.015] = True
        return masks
    good_idx = [j for j, c in enumerate(covs) if c >= 0.03]
    if covs.max() >= 0.05 and len(good_idx) >= 2:
        for i in range(len(masks)):
            if covs[i] >= 0.015:
                continue
            if (0 < i < len(masks) - 1) and (covs[i - 1] >= 0.03) and (covs[i + 1] >= 0.03):
                masks[i] = True
                continue
            j = min(good_idx, key=lambda g: abs(g - i))
            core = raw_masks[j] if raw_masks[j].any() else masks[j]
            if not core.any():
                continue
            fi = frames[idx[i]].astype(np.float32)
            fj = frames[idx[j]].astype(np.float32)
            d_glob = np.median(fi - fj, axis=(0, 1))
            if float(np.abs((fi - d_glob) - fj)[core].mean()) < 20.0:
                masks[i] = True
    return masks


def _detect_robot_masks(frames, idx, run_motion):
    """Per sampled frame: (H, W) bool mask of the robot arm (GroundingDINO + SAM 2.1 + adaptive filter)."""
    import torch
    gd_proc, gd_mod = _gdino()
    s2_proc, s2_mod = _sam2()
    h, w = frames.shape[1:3]
    hw = float(h * w)
    prompt = "robot arm. robotic gripper."
    # Balance dilation (~4.4% of min-dim) to absorb gripper contours/shadows on dark & bimanual arms
    # while still keeping placed objects visible (and `_achieved_in_raw_end` rescues parked-gripper placements).
    k_dil = max(7, int(round(min(h, w) * 0.044)) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
    use_amp = gd_mod.device.type == "cuda"

    # Pass 1: collect candidate boxes across all sampled frames and calibrate adaptive confidence threshold
    frame_cands = []
    all_top_scores = []
    for k in idx:
        img = frames[k]
        inp = gd_proc(images=[img], text=[prompt], return_tensors="pt",
                      size={"shortest_edge": 384, "longest_edge": 560}).to(gd_mod.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out_gd = gd_mod(**inp)
        res = gd_proc.post_process_grounded_object_detection(
            out_gd, inp.input_ids, threshold=0.18, text_threshold=0.18, target_sizes=[(h, w)]
        )[0]
        raw_boxes = res["boxes"].cpu().numpy()
        raw_scores = res["scores"].cpu().numpy()
        cands = []
        for b, sc in sorted(zip(raw_boxes, raw_scores), key=lambda x: -x[1]):
            x0, y0, x1, y1 = [int(np.clip(round(v), 0, lim)) for v, lim in zip(b, (w, h, w, h))]
            if x1 <= x0 or y1 <= y0:
                continue
            area_frac = ((x1 - x0) * (y1 - y0)) / hw
            if area_frac < 0.012 or area_frac > 0.60:
                continue
            # Require genuine arm motion across the box (rejects static baskets/bins brushed by arm)
            mot_p85 = float(np.percentile(run_motion[y0:y1, x0:x1], 85))
            mot_mean = float(run_motion[y0:y1, x0:x1].mean())
            if mot_p85 < 5.0 or mot_mean < 3.5:
                continue
            cands.append((float(sc), [float(x0), float(y0), float(x1), float(y1)]))
        if cands:
            all_top_scores.append(cands[0][0])
        frame_cands.append(cands)

    # Adaptive per-video threshold: high when robot is visually obvious (rejects pitchers/props),
    # gentler on dark/3D-printed arms so grippers are never missed.
    ref_sc = float(np.percentile(all_top_scores, 85)) if all_top_scores else 0.35
    score_thr = max(0.21, min(0.36, 0.58 * ref_sc))

    masks, raw_masks = [], []
    f0, m0 = frames[idx[0]].astype(np.int16), None      # frame 0 and its robot mask judge later pieces
    for k, cands in zip(idx, frame_cands):
        img = frames[k]
        kept = [bx for sc, bx in cands if sc >= score_thr][:4]
        rmask = np.zeros((h, w), dtype=bool)
        if kept:
            sinp = s2_proc(images=img, input_boxes=[kept], return_tensors="pt").to(s2_mod.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                sout = s2_mod(**sinp, multimask_output=True)
            pm = s2_proc.post_process_masks(sout.pred_masks.float().cpu(), sinp["original_sizes"])[0]
            ious = sout.iou_scores.float().cpu()[0]
            for bi in range(pm.shape[0]):
                bx = kept[bi]
                b_area = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                # Union all valid high-IoU SAM2 masks (captures whole articulated arm + gripper + base,
                # not just one sub-link that leaves arm slivers in the plate).
                got_any = False
                for mi in np.argsort(-ious[bi].numpy()):
                    m = pm[bi, mi].numpy() > 0
                    if m0 is not None and _scene_like_frame0(m, img, f0, m0):
                        continue
                    m_area = float(m.sum())
                    if m_area <= 0.48 * hw and m_area <= 1.25 * b_area:
                        if float(ious[bi, mi]) >= 0.65 or not got_any:
                            rmask |= m
                            got_any = True

        raw_masks.append(rmask)
        rmask_dil = cv2.dilate(rmask.astype(np.uint8), kern, iterations=1) > 0
        masks.append(rmask_dil)
        if m0 is None and k == idx[0] and kept:          # only a real frame-0 detection may judge later pieces:
            m0 = rmask_dil                               # if frame 0 missed the robot, it looks like 'scene'

    return _guard_robot_dropouts(np.stack(masks), np.stack(raw_masks), frames, idx)


def _normalize_lab_white_balance(start_img, end_img, valid_mask):
    """Align global Lab (L, a*, b*) offset of end_img to start_img over the quietest 50% of valid pixels.
    Cancels camera auto-exposure & auto-white-balance tint shifts (e.g. green->pink) without distorting objects."""
    if valid_mask.sum() < 200:
        return end_img
    ls = cv2.cvtColor(start_img, cv2.COLOR_RGB2LAB).astype(np.float32)
    le = cv2.cvtColor(end_img, cv2.COLOR_RGB2LAB).astype(np.float32)
    diff = np.linalg.norm(ls - le, axis=-1)
    thr = float(np.percentile(diff[valid_mask], 55))
    quiet = valid_mask & (diff <= max(thr, 3.0))
    if quiet.sum() < 100:
        quiet = valid_mask
    # Additive median shift in perceptual Lab space (handles both brightness and WB tint cleanly)
    dL = float(np.clip(np.median(ls[..., 0][quiet] - le[..., 0][quiet]), -18.0, 18.0))
    da = float(np.clip(np.median(ls[..., 1][quiet] - le[..., 1][quiet]), -10.0, 10.0))
    db = float(np.clip(np.median(ls[..., 2][quiet] - le[..., 2][quiet]), -10.0, 10.0))
    if abs(dL) < 1.5 and abs(da) < 1.0 and abs(db) < 1.0:
        return end_img
    le[..., 0] = np.clip(le[..., 0] + dL, 0, 255)
    le[..., 1] = np.clip(le[..., 1] + da, 0, 255)
    le[..., 2] = np.clip(le[..., 2] + db, 0, 255)
    return cv2.cvtColor(le.astype(np.uint8), cv2.COLOR_LAB2RGB)


def build_plates(frames, use_robot_mask=True, mask_model=None):
    """Build clean per-pixel uncovered start_plate and end_plate (K=1 earliest/latest clean pixel).
    When `mask_model` is provided (a trained robot cut-out model), Grounding DINO + SAM 2.1 are skipped."""
    n, h, w = frames.shape[:3]
    idx = _sample_indices(n)
    samp = frames[idx]
    run_motion = _frame_motion_envelope(frames)
    still = _still_mask(frames, idx)
    if not use_robot_mask:
        rmasks = np.zeros((len(idx), h, w), dtype=bool)
    elif mask_model is not None:
        raw = mask_model(frames, idx, run_motion)
        dil_frac = float(getattr(mask_model, "dilate_frac", 0.065))
        k_dil = max(7, int(round(min(h, w) * dil_frac)) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
        rmasks = np.stack([cv2.dilate(m.astype(np.uint8), kern, iterations=1) > 0 for m in raw])
    else:
        rmasks = _detect_robot_masks(frames, idx, run_motion)

    # Moving pixels right next to the robot are motion blur, shadow or cable: never fill a plate with them
    k_halo = max(7, int(round(min(h, w) * HALO_FRAC)) | 1)
    halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_halo, k_halo))
    near = np.stack([cv2.dilate(m.astype(np.uint8), halo) > 0 for m in rmasks])

    half = max(1, (n - 1) // 2)
    s_pos = [i for i, k in enumerate(idx) if k <= half] or [0]
    e_pos = [i for i, k in enumerate(idx) if k >= half] or [len(idx) - 1]

    def _pick_first_clean(positions, from_end=False):
        """Per pixel, pick the SINGLE earliest (start) or latest (end) still robot-free observation,
        matching local border exposure when filling holes from another timestamp so auto-exposure
        or shadow shifts never leave sharp cutout seams on bare surfaces."""
        order = list(reversed(positions)) if from_end else list(positions)
        plate = np.zeros((h, w, 3), np.uint8)
        got = np.zeros((h, w), dtype=bool)
        ring_k = np.ones((15, 15), np.uint8)
        for strict in (True, False):
            for p in order:
                ok = (still[p] & ~rmasks[p] if strict else ~near[p]) & (~got)
                if ok.any():
                    src = samp[p]
                    if got.any():
                        ring = (cv2.dilate(ok.astype(np.uint8), ring_k) > 0) & got & (~rmasks[p])
                        ref = ring if int(ring.sum()) >= 30 else (got & (~rmasks[p]))
                        if int(ref.sum()) >= 30:
                            shift = np.clip(
                                np.median(plate[ref].astype(np.float32) - src[ref].astype(np.float32), axis=0),
                                -35.0, 35.0,
                            )
                            if float(np.max(np.abs(shift))) >= 1.5:
                                src = np.clip(src.astype(np.float32) + shift, 0, 255).astype(np.uint8)
                    plate[ok] = src[ok]
                    got[ok] = True
            if got.all():
                break
        return plate, got

    start_plate, has_start = _pick_first_clean(s_pos, from_end=False)
    end_plate, has_end = _pick_first_clean(e_pos, from_end=True)

    # Permanent robot base/fixture (never uncovered in >=92% of sampled frames) is never comparable world,
    # while pick/place zones cleanly uncovered at both start and end stay valid.
    robot_cov = rmasks.mean(axis=0).astype(np.float32)
    valid_world = has_start & has_end & (robot_cov < 0.92)
    valid_world = cv2.erode(valid_world.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0

    # Cancel global camera auto-exposure & auto-white-balance shifts between start and end
    end_plate = _normalize_lab_white_balance(start_plate, end_plate, valid_world)

    # Zero-cliff fill: non-valid pixels get identical RGB in start & end so DINOv2 sees zero fake edges
    fallback = frames[0]
    fill = np.where(has_start[..., None], start_plate, np.where(has_end[..., None], end_plate, fallback))
    inv = ~valid_world
    start_clean = start_plate.copy()
    end_clean = end_plate.copy()
    start_clean[inv] = fill[inv]
    end_clean[inv] = fill[inv]

    return dict(
        start_plate=start_clean,
        end_plate=end_clean,
        valid_world=valid_world,
        robot_cov=robot_cov,
        start_robot_mask=rmasks[0],
        end_robot_mask=rmasks[-1],
        raw_start=frames[0],
        raw_end=frames[-1],
    )
