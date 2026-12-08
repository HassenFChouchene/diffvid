"""Fast built-in Apache-2.0 robot-arm occupancy mask (`(N, 16, 16)` float32) for public mode.

Uses batched Grounding DINO tiny + SAM 2.1 small (both Apache-2.0) on ~12 strategic keyframes
(opening, mid-run, and closing frames) and smoothly propagates the robot occupancy to all `N`
frames using keyframe interpolation gated by per-frame motion against the static scene.

When no external `--mask-model` is provided, `compare(..., channels=True)` runs this once per
video (~2-3 s on GPU) and reuses the resulting `(N, 16, 16)` mask across:
  1. `spatial_diff` (suppresses arm-motion false alarms in `MID-RUN DIFF` / `END DIFF`)
  2. `object_diff` (builds sharp robot-free start/end plates in ~15 ms without re-running SAM 2.1)
  3. `arm_diff` (enables multi-ref stuck-arm detection and `--arm-diff` out of the box)
"""
import cv2
import numpy as np


def _keyframe_indices(n, n_mid=4):
    """Select ~12 strategic keyframes covering start (30%), middle (30-72%), and end (72-100%)."""
    if n <= 12:
        return np.arange(n, dtype=int)
    s_idx = [0, max(1, int(0.14 * (n - 1))), max(2, int(0.28 * (n - 1)))]
    m_idx = np.linspace(int(0.36 * (n - 1)), int(0.66 * (n - 1)), n_mid).astype(int).tolist()
    e_idx = [
        int(0.74 * (n - 1)),
        int(0.83 * (n - 1)),
        int(0.91 * (n - 1)),
        max(0, n - 3),
        n - 1,
    ]
    return np.array(sorted(set(s_idx + m_idx + e_idx)), dtype=int)


def _motion_envelope(frames):
    """Exposure-invariant per-pixel 92nd-percentile motion across the clip."""
    n = len(frames)
    step = max(1, n // 32)
    sub = frames[::step].astype(np.float32)
    if len(sub) < 2:
        return np.zeros(frames.shape[1:3], np.float32)
    df = np.diff(sub, axis=0)
    df -= np.median(df, axis=(1, 2), keepdims=True)
    return np.percentile(np.abs(df).mean(-1), 92, axis=0)


def _propagate_keyframes_to_grid(kf_idx, kf_masks, frames, grid=16):
    """Interpolate `(K, H, W)` bool keyframe masks onto `(N, grid, grid)` float32 occupancy.

    Between keyframes, takes linear interpolation of neighboring keyframe occupancy boosted where
    the intermediate frame visually departs from the static median background (captures fast mid-run
    arm sweeps without blurring static table objects).
    """
    n = len(frames)
    kf_g = np.stack([
        cv2.resize(m.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
        for m in kf_masks
    ])
    if len(kf_idx) == n:
        return np.clip(kf_g, 0.0, 1.0).astype(np.float32)

    # Static median background at grid resolution for fast mid-frame motion boost
    sub_step = max(1, n // 24)
    small = np.stack([
        cv2.resize(f, (grid, grid), interpolation=cv2.INTER_AREA) for f in frames
    ]).astype(np.float32)
    bg = np.median(small[::sub_step], axis=0)
    # Normalize per-frame exposure shift before measuring departure from static background
    diff_bg = small - bg[None]
    diff_bg -= np.median(diff_bg, axis=(1, 2), keepdims=True)
    fg_mag = np.clip(np.abs(diff_bg).mean(-1) / 28.0, 0.0, 1.0)

    out = np.zeros((n, grid, grid), dtype=np.float32)
    k_pos = 0
    K = len(kf_idx)
    for t in range(n):
        while k_pos + 1 < K and kf_idx[k_pos + 1] <= t:
            k_pos += 1
        t0 = int(kf_idx[k_pos])
        if t <= t0 or k_pos == K - 1:
            out[t] = kf_g[k_pos]
            continue
        t1 = int(kf_idx[k_pos + 1])
        a = float(t - t0) / max(t1 - t0, 1)
        lin = (1.0 - a) * kf_g[k_pos] + a * kf_g[k_pos + 1]
        # Union envelope between adjacent keyframes gated by actual foreground motion in frame t
        env = np.maximum(kf_g[k_pos], kf_g[k_pos + 1])
        # Keep keyframe mask strong near keyframes and allow smooth sweep through motion cells
        swept = np.maximum(lin, env * fg_mag[t])
        out[t] = np.clip(swept, 0.0, 1.0)
    return out


def _strip_static_bg_bleed(m, img, f0, m0):
    """Strip large static background slabs (e.g. a dark turntable or tray touching a dark arm)
    that SAM 2.1 merged into a single combined mask with the robot arm.

    Any large solid component (`>= 3.5%` of frame after morphological opening) outside frame-0's
    robot mask (`~m0`) that still matches frame 0 pixel-for-pixel (`max|img - f0| < 18`) is
    static scene background, never the moving robot arm.
    """
    if m0 is None or not m.any():
        return m
    hw = float(m.shape[0] * m.shape[1])
    same0 = np.abs(img.astype(np.int16) - f0).max(-1) < 18
    cand = m & (~m0) & same0
    if float(cand.sum()) < 0.035 * hw:
        return m
    k_open = max(7, int(round(min(m.shape[:2]) * 0.032)) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    opened = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, kern) > 0
    if not opened.any():
        return m
    nc, lab = cv2.connectedComponents(opened.astype(np.uint8), connectivity=8)
    strip = np.zeros_like(m, dtype=bool)
    for ci in range(1, nc):
        comp = (lab == ci)
        if float(comp.sum()) >= 0.035 * hw:
            grow = cv2.dilate(comp.astype(np.uint8), kern) > 0
            strip |= (grow & cand)
    if not strip.any():
        return m
    return m & (~strip)


def estimate_robot_cover(frames, grid=16, log=None, return_keyframes=False):
    """Estimate `(N, grid, grid)` float32 robot-arm occupancy mask using Apache-2.0 Grounding DINO + SAM 2.1.

    Uses a single batched Grounding DINO pass over ~12 keyframes + SAM 2.1 mask refinement, then
    propagates cleanly to all `N` frames. Returns zeros if no robot arm is detected.
    When `return_keyframes=True`, returns `(grid_cover, (kf_idx, tight_masks))` so `object_diff`
    can build pixel-sharp start/end plates directly from the full-res SAM 2.1 masks without
    16x16 quantization halo loss around a stuck gripper.
    """
    import torch
    from .world.models import _gdino, _sam2
    from .world.plates import _guard_robot_dropouts, _scene_like_frame0

    _log = log or (lambda _m: None)
    n, h, w = frames.shape[:3]
    if n < 2:
        z = np.zeros((n, grid, grid), dtype=np.float32)
        return (z, (np.arange(n, dtype=int), np.zeros((n, h, w), dtype=bool))) if return_keyframes else z

    kf_idx = _keyframe_indices(n)
    kf_imgs = [frames[k] for k in kf_idx]
    run_motion = _motion_envelope(frames)
    hw = float(h * w)

    gd_proc, gd_mod = _gdino()
    s2_proc, s2_mod = _sam2()
    use_amp = gd_mod.device.type == "cuda"
    prompt = "robot arm. robotic gripper. person. human hand."

    # Single batched Grounding DINO forward pass across all keyframes
    inp = gd_proc(
        images=kf_imgs,
        text=[prompt] * len(kf_imgs),
        return_tensors="pt",
        size={"shortest_edge": 384, "longest_edge": 560},
    ).to(gd_mod.device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out_gd = gd_mod(**inp)
    results = gd_proc.post_process_grounded_object_detection(
        out_gd, inp.input_ids, threshold=0.18, text_threshold=0.18,
        target_sizes=[(h, w)] * len(kf_imgs),
    )

    frame_cands = []
    all_top_scores = []
    for res in results:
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
            mot_p85 = float(np.percentile(run_motion[y0:y1, x0:x1], 85))
            mot_mean = float(run_motion[y0:y1, x0:x1].mean())
            if mot_p85 < 5.0 or mot_mean < 3.5:
                continue
            cands.append((float(sc), [float(x0), float(y0), float(x1), float(y1)]))
        if cands:
            all_top_scores.append(cands[0][0])
        frame_cands.append(cands)

    ref_sc = float(np.percentile(all_top_scores, 85)) if all_top_scores else 0.35
    score_thr = max(0.21, min(0.36, 0.58 * ref_sc))

    k_dil = max(5, int(round(min(h, w) * 0.036)) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil))
    masks, raw_masks = [], []
    f0, m0 = frames[kf_idx[0]].astype(np.int16), None

    kf_arr = np.stack(kf_imgs, axis=0).astype(np.int16)
    n_kf = len(kf_imgs)

    def _is_static_object(mask: np.ndarray, cur_img: np.ndarray) -> bool:
        """True if `mask` stays visually unchanged across >=75% of keyframes (stationary tabletop object, not moving arm)."""
        if n_kf < 4 or int(mask.sum()) < 20:
            return False
        cur_p = cur_img[mask].astype(np.int16)
        diffs = np.abs(kf_arr[:, mask] - cur_p[None, :, :]).mean(axis=(1, 2))
        return float((diffs < 10.0).mean()) >= 0.75

    for k, img, cands in zip(kf_idx, kf_imgs, frame_cands):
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
                got_any = False
                for mi in np.argsort(-ious[bi].numpy()):
                    m = pm[bi, mi].numpy() > 0
                    if _is_static_object(m, img):
                        continue
                    if m0 is not None and _scene_like_frame0(m, img, f0, m0):
                        continue
                    if m0 is not None:
                        m = _strip_static_bg_bleed(m, img, f0, m0)
                    m_area = float(m.sum())
                    if m_area <= 0.0:
                        continue
                    if m_area <= 0.48 * hw and m_area <= 1.25 * b_area:
                        if float(ious[bi, mi]) >= 0.65 or not got_any:
                            rmask |= m
                            got_any = True
        raw_masks.append(rmask)
        rmask_dil = cv2.dilate(rmask.astype(np.uint8), kern, iterations=1) > 0
        masks.append(rmask_dil)
        if m0 is None and k == kf_idx[0] and kept:
            m0 = rmask_dil

    # Guard dropouts using dilated masks, then propagate UN-DILATED tight arm masks so callers
    # (`spatial_diff` SPATIAL_ROBOT_RING=1 and `object_diff._upsample_rob`) dilate exactly once!
    guarded = _guard_robot_dropouts(np.stack(masks), np.stack(raw_masks), frames, kf_idx)
    raw_arr = np.stack(raw_masks)
    # Where dropout guard forced a full-frame mask (covs < 0.015), keep the guard mask
    tight_masks = np.where(guarded.reshape(len(guarded), -1).mean(1)[:, None, None] > 0.95, guarded, raw_arr)
    cov = float(tight_masks.mean())
    _log(f"    robot mask ready ({len(kf_idx)} keyframes -> {n} frames, mean arm cover {cov * 100:.1f}%)")
    grid_cov = _propagate_keyframes_to_grid(kf_idx, tight_masks, frames, grid=grid)
    return (grid_cov, (kf_idx, tight_masks)) if return_keyframes else grid_cov
