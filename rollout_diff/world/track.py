"""SAM 2.1 object tracking, change onsets, and the adapter to rollout-diff's HTML report."""
import cv2
import numpy as np

from .compare import compare_world
from .config import G, TRACK_MAX
from .models import _sam2_video


def track_object_sam2(frames, seed_box_norm, fps=10, step=2):
    """Track an auto-discovered world object across `frames` using SAM 2.1 video propagation (Apache-2.0).

    Args:
        frames        : (N, H, W, 3) uint8 RGB frames at `fps`
        seed_box_norm : [x0, y0, x1, y1] normalized box at frame 0
        step          : temporal stride (step=2 tracks at 5 fps -> ~5 s per 10 s video on an 8 GB GPU)

    Returns dict with per-frame (length N) masks on the G x G grid, normalized boxes, areas,
    `lost` bool (True if object vanished permanently before the end), and `lost_frame` (last
    frame where the object was solidly visible before disappearing, e.g. exact drop frame).
    """
    import torch
    n, h, w = frames.shape[:3]
    sub_idx = list(range(0, n, max(1, step)))
    if sub_idx[-1] != n - 1:
        sub_idx.append(n - 1)
    sub_frames = [frames[k] for k in sub_idx]
    x0, y0, x1, y1 = seed_box_norm
    box_px = [float(x0 * w), float(y0 * h), float(x1 * w), float(y1 * h)]

    vp, vm, dev, dtype = _sam2_video()
    sess = vp.init_video_session(
        video=sub_frames,
        inference_device=dev,
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=dtype,
    )
    vp.add_inputs_to_inference_session(
        inference_session=sess, frame_idx=0, obj_ids=[1], input_boxes=[[box_px]]
    )

    sub_areas = []
    sub_boxes = []
    sub_grid = []
    with torch.no_grad():
        vm(inference_session=sess, frame_idx=0)
        for out in vm.propagate_in_video_iterator(sess):
            pm = vp.post_process_masks([out.pred_masks], original_sizes=[[h, w]], binarize=False)[0][0, 0].float().cpu().numpy()
            m = pm > 0.0
            area = int(m.sum())
            sub_areas.append(area)
            if area > 0:
                ys, xs = np.nonzero(m)
                sub_boxes.append([round(float(xs.min()) / w, 4), round(float(ys.min()) / h, 4),
                                  round(float(xs.max() + 1) / w, 4), round(float(ys.max() + 1) / h, 4)])
                gm = cv2.resize(m.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA)
                sub_grid.append(np.clip(gm * 1.4, 0.0, 1.0))
            else:
                sub_boxes.append(None)
                sub_grid.append(np.zeros((G, G), np.float32))

    # Nearest-neighbor upsample tracked arrays back to all N frames
    areas = np.zeros(n, np.int32)
    boxes = [None] * n
    grid_masks = np.zeros((n, G, G), np.float32)
    sub_arr = np.array(sub_idx, dtype=int)
    for k in range(n):
        j = int(np.argmin(np.abs(sub_arr - k)))
        areas[k] = sub_areas[j]
        boxes[k] = sub_boxes[j]
        grid_masks[k] = sub_grid[j]

    init_area = max(1, int(np.median(sub_areas[:max(1, min(3, len(sub_areas)))])))
    # Solidly visible = at least 22% of initial mask area (ignores tiny 5% tracking residue after drop)
    solid = areas >= max(25, int(0.22 * init_area))
    tail_n = max(2, fps // 2)
    lost = bool(solid[:max(1, n // 3)].any() and not solid[-tail_n:].any())
    solid_idx = np.flatnonzero(solid)
    lost_frame = int(solid_idx[-1]) if (lost and len(solid_idx)) else None
    lost_box = boxes[lost_frame] if (lost_frame is not None and boxes[lost_frame] is not None) else seed_box_norm
    # First frame the tracked box centre is more than one object size away from where it started
    sx, sy, size = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
    away = [k for k, b in enumerate(boxes) if b is not None and solid[k]
            and np.hypot((b[0] + b[2]) / 2 - sx, (b[1] + b[3]) / 2 - sy) > size]
    left_frame = away[0] if away else None

    return dict(
        areas=areas,
        boxes=boxes,
        grid_masks=grid_masks,
        init_area=init_area,
        lost=lost,
        lost_frame=lost_frame,
        lost_box=lost_box,
        left_frame=left_frame,
    )


def _region_onset(frames, start_plate, end_plate, mask_g):
    """Find the frame index `t` in `frames` where `mask_g` (G x G bool) transitions persistently
    from `start_plate` toward `end_plate` (e.g. exact second a spill appears or cube leaves)."""
    if mask_g is None or not mask_g.any() or len(frames) < 2:
        return max(0, len(frames) - 1)
    h, w = frames.shape[1:3]
    m_px = cv2.resize(mask_g.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    if not m_px.any():
        return max(0, len(frames) - 1)
    s0 = cv2.cvtColor(start_plate, cv2.COLOR_RGB2LAB).astype(np.float32)[m_px]
    s1 = cv2.cvtColor(end_plate, cv2.COLOR_RGB2LAB).astype(np.float32)[m_px]
    # Per frame, measure closeness to end_plate vs start_plate inside mask_g
    progress = np.empty(len(frames), np.float32)
    for k, fr in enumerate(frames):
        fk = cv2.cvtColor(fr, cv2.COLOR_RGB2LAB).astype(np.float32)[m_px]
        d0 = np.linalg.norm(fk - s0, axis=-1).mean()
        d1 = np.linalg.norm(fk - s1, axis=-1).mean()
        progress[k] = d0 / max(d0 + d1, 1e-4)
    # Last frame before the region stays persistently closer to end_plate (>0.55) until the end
    below = np.flatnonzero(progress < 0.52)
    return int(min(len(frames) - 1, below[-1] + 1)) if len(below) else 0


def spot_world(fa, fb, res, use_robot_mask=True, goods=(), change_model=None, mask_model=None, match_model=None):
    """Adapter from compare_world() to rollout-diff's HTML report `spatial` dictionary.

    Fixes two critical UX pitfalls:
      1. When DTW `open_end` stops early (e.g. B ended early), appends a final outcome step
         `(len_a_trimmed - 1, len_b_trimmed - 1)` so A's TRUE final state (e.g. cube in basket)
         is always shown next to B's final state (empty basket) — never A frozen mid-run!
      2. Computes the exact onset frame of every EXTRA CHANGE / WRONG PLACE (and object-vanish
         moment for MISSING OUTCOME) so the timeline & heatmap light up the exact second the
         spill or drop happens, not just the last frame.
    """
    wres = compare_world(fa, fb, use_robot_mask=use_robot_mask, goods=goods,
                         change_model=change_model, mask_model=mask_model, match_model=match_model)
    wa, wb = wres["world_a"], wres["world_b"]
    fps = res.get("fps", 10)
    sa, ea = res["trim_a"]
    sb, eb = res["trim_b"]
    len_a_tr, len_b_tr = max(1, ea - sa), max(1, eb - sb)

    # Ensure the path reaches the true final frame of BOTH A and B so outcome comparisons
    # always display A's actual end frame next to B's actual end frame.
    path = res["path"]
    if path and (path[-1][0] != len_a_tr - 1 or path[-1][1] != len_b_tr - 1):
        path.append((len_a_tr - 1, len_b_tr - 1))
        if "cost" in res and res["cost"]:
            res["cost"].append(res["cost"][-1])

    S = len(path)
    last = max(0, S - 1)
    ia_last, jb_last = path[last] if S else (0, 0)
    jb_of_step = np.array([j + sb for _, j in path], dtype=int) if S else np.zeros(0, int)
    step_for_b = lambda b_idx: int(np.argmin(np.abs(jb_of_step - b_idx))) if S else 0

    curve = np.zeros(S, np.float32)
    heat = np.zeros((S, G, G), np.uint8)
    items = []

    for f in wres["findings"]:
        kind = f["kind"]
        mask_b = f.get("mask_b")
        mask_a = f.get("mask_a")
        onset_step = last
        detail = f.get("detail", "")

        if kind == "SETUP DIFF":
            onset_step = 0
        elif not f.get("info") and kind in ("EXTRA CHANGE", "WRONG PLACE", "END DIFF") and mask_b is not None:
            t_b = _region_onset(fb, wb["plates"]["start_plate"], wb["plates"]["end_plate"], mask_b)
            onset_step = step_for_b(t_b)
            detail = f"{detail} (starts around B {t_b / fps:.1f} s)"
            h_src = np.maximum(wb["score_map"], wres["heat_end"]) if kind == "END DIFF" else wb["score_map"]
            h_u8 = np.clip(np.where(mask_b, h_src, 0.0) * 255.0, 0, 255).astype(np.uint8)
            for s_idx in range(onset_step, S):
                heat[s_idx] = np.maximum(heat[s_idx], h_u8)
                curve[s_idx] = max(curve[s_idx], float(min(1.0, f["score"])))
        elif not f.get("info") and kind == "MISSING OUTCOME" and mask_a is not None:
            # Show missing outcome clearly at the true end state (A end vs B end)
            tail = min(S, max(2, fps // 2))
            h_u8 = np.clip(np.where(mask_a, wa["score_map"], 0.0) * 255.0, 0, 255).astype(np.uint8)
            for s_idx in range(max(0, S - tail), S):
                heat[s_idx] = np.maximum(heat[s_idx], h_u8)
                curve[s_idx] = max(curve[s_idx], float(min(1.0, f["score"])))

        ia_on, jb_on = path[onset_step] if S else (0, 0)
        end_st = 0 if kind == "SETUP DIFF" else last
        ia_end, jb_end = path[end_st] if S else (0, 0)
        items.append(dict(
            kind=kind,
            a=[int(ia_on), int(ia_end)],
            b=[int(jb_on), int(jb_end)],
            step=onset_step,
            end_step=end_st,
            peak_step=end_st,
            score=round(float(f["score"]), 2),
            thr=0.5,
            box=f.get("box"),
            box_a=f.get("box_a", f.get("box")),
            frames=int(max(0, end_st - onset_step)),
            info=bool(f.get("info", False)),
            detail=detail,
        ))

    # SAM 2.1 follows every object that leaves its start spot in B (up to TRACK_MAX, largest first) and the object it
    # is paired with in A. Lost in B is a real difference when A keeps it in view, or A loses it over 1 s later on the
    # aligned timeline (dropped on the way vs put into the basket); an unpaired object counts only if B misses an outcome.
    has_missing = any(it["kind"] == "MISSING OUTCOME" and not it["info"] for it in items)
    if S and wb is not None:
        events_a = wres.get("events_a", wa["events"])
        pair_a = {j: i for i, j, _, _ in wres["matched"]}
        sa_trim = res["trim_a"][0]
        moved_b = [(j, e) for j, e in enumerate(wb["events"]) if e["role"] == "VANISHED"][:TRACK_MAX]
        for j, vb in moved_b:
            trk = track_object_sam2(fb, vb["box"], fps=fps, step=2)
            t_left = trk["left_frame"] if trk["left_frame"] is not None else min(
                _region_onset(fb, wb["plates"]["start_plate"], wb["plates"]["end_plate"], vb["mask"]),
                trk["lost_frame"] if trk["lost_frame"] is not None else len(fb))
            b_lost = bool(trk["lost"] and trk["lost_frame"] is not None)
            ea = events_a[pair_a[j]] if j in pair_a else None
            a_lost_at, a_text = None, "no matching object in A"
            if ea is not None and ea["role"] == "VANISHED":
                trk_a = track_object_sam2(fa, ea["box"], fps=fps, step=2)
                t_left_a = trk_a["left_frame"] if trk_a["left_frame"] is not None else min(
                    _region_onset(fa, wa["plates"]["start_plate"], wa["plates"]["end_plate"], ea["mask"]),
                    trk_a["lost_frame"] if trk_a["lost_frame"] is not None else len(fa))
                a_lost_at = trk_a["lost_frame"] if (trk_a["lost"] and trk_a["lost_frame"] is not None) else len(fa)
                a_text = f"A: leaves its spot at {t_left_a / fps:.1f} s, " + (
                    f"lost from view at {a_lost_at / fps:.1f} s" if a_lost_at < len(fa) else "in view to the end")
            if b_lost:
                t_drop = trk["lost_frame"]
                st_drop = step_for_b(t_drop)
                a_at_drop = path[st_drop][0] + sa_trim                  # A's frame at the same point of the job
                earlier = (a_lost_at - a_at_drop > fps) if a_lost_at is not None else has_missing
            if b_lost and earlier:
                st_start = max(0, st_drop - max(5, int(1.5 * fps)))
                ia_s, jb_s = path[st_start]
                ia_d, jb_d = path[st_drop]
                items.append(dict(
                    kind="OBJECT LOST",
                    a=[int(ia_s), int(ia_d)],
                    b=[int(jb_s), int(jb_d)],
                    step=st_start,
                    end_step=st_drop,
                    peak_step=st_drop,
                    score=1.0,
                    thr=0.5,
                    box=trk["lost_box"],
                    box_a=ea["box"] if ea is not None else vb["box"],
                    frames=max(1, st_drop - st_start + 1),
                    info=False,
                    detail=f"B: leaves its spot at {t_left / fps:.1f} s, lost from view at {t_drop / fps:.1f} s "
                           f"(last seen here) | {a_text}",
                    track=trk["boxes"], left_frame=int(t_left), lost_frame=int(t_drop),   # B frame -> box (or None)
                ))
                # Paint live tracked object heatmap leading right up to the drop frame
                for s_idx in range(st_start, min(S, st_drop + 3)):
                    b_f = int(jb_of_step[s_idx])
                    if 0 <= b_f < len(trk["grid_masks"]):
                        h_t = np.clip(trk["grid_masks"][b_f] * 255.0, 0, 255).astype(np.uint8)
                        if h_t.max() > 0:
                            heat[s_idx] = np.maximum(heat[s_idx], h_t)
                            curve[s_idx] = max(curve[s_idx], 0.90 if s_idx >= st_drop - 2 else 0.55)
            else:
                st_left = step_for_b(t_left)
                ia_d, jb_d = path[st_left]
                items.append(dict(
                    kind="MID-RUN DIFF",
                    a=[int(ia_d), int(ia_d)],
                    b=[int(jb_d), int(jb_d)],
                    step=st_left,
                    end_step=min(last, st_left + max(1, fps // 2)),
                    peak_step=st_left,
                    score=round(float(vb["peak"]), 2),
                    thr=0.5,
                    box=vb["box"],
                    box_a=ea["box"] if ea is not None else vb["box"],
                    frames=max(1, fps // 2),
                    info=True,
                    detail=f"B: leaves its spot at {t_left / fps:.1f} s, " + (
                        f"lost from view at {trk['lost_frame'] / fps:.1f} s" if b_lost else "in view to the end")
                           + f" | {a_text}",
                    track=trk["boxes"], left_frame=int(t_left),
                    lost_frame=int(trk["lost_frame"]) if b_lost else len(fb) - 1,
                ))

    real = [it for it in items if not it["info"]]
    # Put OBJECT LOST / EXTRA CHANGE first if present so key cards highlight the exact failure moment + outcome
    peaks = []
    for it in real[:3]:
        peaks.append(dict(step=it["peak_step"], score=it["score"], label=it["kind"], box=it["box"]))
    return dict(
        curve=curve,
        heat=heat,
        end_score=round(float(wres["score"]), 3),
        end_thr=0.5,
        mid_thr=0.5,
        setup_score=0.0,
        items=items,
        peaks=peaks,
    )
