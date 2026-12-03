"""Point-tracking channel powered by LocoTrack-S (Cho et al., ECCV 2024; 100% Apache-2.0, 33 MB).

Tracks dense object query points forward and backward across runs A and B (~1 s/run on GPU in bf16)
while filtering out occluded frames and robot-arm overlap (`rob`), giving:
  1. Motion-enriched OBJECT DIFFs: exact origin -> destination trajectory, total path length vs net
     displacement (detects dragging/fumbling vs clean transport vs never moved even under a stuck arm),
     and a polyline `track` rendered as a motion arrow in the HTML report.
  2. Optional mid-run object motion/knock/drop checks (`compare_tracks`) for objects disturbed mid-run.
"""
import functools

import cv2
import numpy as np

LOCOTRACK_REPO = "hamacojr/LocoTrack-pytorch-weights"
LOCOTRACK_FILE = "locotrack_small.ckpt"
LOCOTRACK_REVISION = "a8754d0edfd9e53713dcb31ee21734aac8b727cf"   # pinned: a later upload to that repo is never used


@functools.lru_cache(maxsize=1)
def _locotrack_model():
    """Load and cache LocoTrack-S (Apache-2.0, ~8.2M params, 33 MB) on CUDA or CPU."""
    try:
        import torch
        from huggingface_hub import hf_hub_download
        from ._locotrack.locotrack_model import LocoTrack
    except ImportError as exc:
        raise ImportError(
            "Point tracking (--track) requires einops and huggingface-hub: pip install 'rollout-diff[track]'"
        ) from exc
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = hf_hub_download(repo_id=LOCOTRACK_REPO, filename=LOCOTRACK_FILE, repo_type="dataset",
                           revision=LOCOTRACK_REVISION)
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)    # tensors only: a changed file cannot run code
    sd = raw.get("state_dict", raw)
    sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
    model = LocoTrack(model_size="small").to(dev).eval()
    model.load_state_dict(sd, strict=True)
    return model, dev


def track_points(frames, q_txy, rob=None, max_frames=64, model_pair=None):
    """Track normalized query points `q_txy` = [(t_frac, x_norm, y_norm), ...] across `frames` (N, H, W, 3).

    Returns dict with:
      tracks: (P, T, 2) float32 normalized [x, y] in [0, 1]
      occ:    (P, T) bool occlusion mask
      clear:  (P, T) bool (visible AND outside 1-cell dilated robot mask)
      fidx:   (T,) int frame indices into `frames`
    """
    import torch

    if frames is None or len(frames) < 2 or not q_txy:
        return None
    model, dev = model_pair if model_pair is not None else _locotrack_model()
    n, h, w = frames.shape[:3]
    stride = max(1, int(np.ceil(n / max_frames)))
    fidx = np.arange(0, n, stride)
    if fidx[-1] != n - 1:
        fidx = np.append(fidx, n - 1)
    vid = frames[fidx]
    T = len(vid)
    rob_sub = rob[fidx] if rob is not None and len(rob) == n else None

    ql = []
    for tf, xn, yn in q_txy:
        tq = int(round(np.clip(tf, 0.0, 1.0) * (T - 1)))
        if rob_sub is not None:
            rg = rob_sub.shape[1]
            rx = min(rg - 1, max(0, int(xn * rg)))
            ry = min(rg - 1, max(0, int(yn * rg)))
            if rob_sub[tq, ry, rx] >= 0.18:
                free = np.flatnonzero(rob_sub[:, ry, rx] < 0.18)
                if len(free):
                    tq = int(free[np.argmin(np.abs(free - tq))])
        ql.append([float(tq), float(np.clip(yn, 0.0, 1.0) * h), float(np.clip(xn, 0.0, 1.0) * w)])

    qp = torch.tensor(ql, dtype=torch.float32, device=dev)[None]
    use_bf16 = (dev == "cuda") and torch.cuda.is_bf16_supported()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = model.inference(vid[None], qp, query_chunk_size=64, resolution=(256, 256), query_format="tyx")
    tr = out["tracks"][0].float().cpu().numpy()
    occ = out["occlusion"][0].cpu().numpy()
    tr_n = np.stack([tr[..., 0] / max(w, 1), tr[..., 1] / max(h, 1)], axis=-1).astype(np.float32)

    clear = ~occ
    if rob_sub is not None:
        rg = rob_sub.shape[1]
        k3 = np.ones((3, 3), np.uint8)
        rob_dil = np.stack([cv2.dilate((r >= 0.18).astype(np.uint8), k3) > 0 for r in rob_sub])
        tx = np.clip((tr_n[..., 0] * rg).astype(int), 0, rg - 1)
        ty = np.clip((tr_n[..., 1] * rg).astype(int), 0, rg - 1)
        tt = np.broadcast_to(np.arange(T)[None, :], tx.shape)
        clear = clear & (~rob_dil[tt, ty, tx])
    return dict(tracks=tr_n, occ=occ, clear=clear, fidx=fidx, n_orig=n)


def summarize_box_tracks(tr_dict, indices, fps=10):
    """Aggregate tracked points belonging to one object box into robust motion statistics & polyline."""
    if tr_dict is None or not indices:
        return None
    tr, cl, fidx = tr_dict["tracks"], tr_dict["clear"], tr_dict["fidx"]
    T = tr.shape[1]
    net_ds, path_ls, starts, ends, t_moves = [], [], [], [], []
    # Collect per-time median across clear points for clean arrow polyline
    t_xy = []
    for i in indices:
        ci = np.flatnonzero(cl[i])
        if len(ci) < 3:
            continue
        pts = tr[i, ci]
        p0 = np.median(pts[:min(3, len(pts))], axis=0)
        pe = np.median(pts[-min(3, len(pts)):], axis=0)
        nd = float(np.linalg.norm(pe - p0))
        if len(pts) >= 5:
            sm = np.stack([
                np.median(np.lib.stride_tricks.sliding_window_view(pts[:, d], 3), axis=-1) for d in (0, 1)
            ], axis=-1)
            steps = np.linalg.norm(np.diff(sm, axis=0), axis=-1)
            pl = float(steps[steps > 0.015].sum())
        else:
            pl = nd
        net_ds.append(nd)
        path_ls.append(pl)
        starts.append(p0)
        ends.append(pe)
        d0 = np.linalg.norm(pts - p0, axis=-1)
        mv = np.flatnonzero(d0 > 0.06)
        if len(mv):
            t_moves.append(float(fidx[ci[mv[0]]]) / max(fps, 1))
    if not net_ds:
        return None

    for t in range(T):
        ok = [i for i in indices if cl[i, t]]
        if len(ok) >= max(2, len(indices) // 3):
            med = np.median(tr[ok, t], axis=0)
            t_xy.append([round(float(med[0]), 4), round(float(med[1]), 4)])
    # Downsample polyline to at most 14 waypoints while keeping endpoints
    if len(t_xy) > 14:
        pick = np.linspace(0, len(t_xy) - 1, 14).astype(int)
        t_xy = [t_xy[k] for k in pick]

    p0m = np.median(starts, axis=0)
    pem = np.median(ends, axis=0)
    return dict(
        net_disp=float(np.median(net_ds)),
        path_len=float(np.median(path_ls)),
        origin=[round(float(p0m[0]), 3), round(float(p0m[1]), 3)],
        dest=[round(float(pem[0]), 3), round(float(pem[1]), 3)],
        moved_at_s=round(float(np.median(t_moves)), 1) if t_moves else None,
        polyline=t_xy,
        n_valid=len(net_ds),
    )


def enrich_object_diffs(fa, fb, items, res, ra=None, rb=None, max_frames=64, model_pair=None):
    """Enrich detected OBJECT DIFF items with LocoTrack-S point trajectories (zero extra false items).

    Queries a 3x3 cluster inside each OBJECT DIFF box backward from t=end in B (and in A for
    'did not change in B' / 'not placed here in B' items) in one single GPU pass (~1 s), appending
    plain-English trajectory facts and attaching `track` polylines for HTML/MP4 arrow overlays.
    """
    if fb is None or not items:
        return items
    fps = res.get("fps", 10)
    obj_indices = [k for k, it in enumerate(items) if it.get("kind") == "OBJECT DIFF" and it.get("box") and not it.get("info")]
    if not obj_indices:
        return items

    q_b, map_b = [], {}
    q_a, map_a = [], {}
    for k in obj_indices[:6]:
        it = items[k]
        x0, y0, x1, y1 = it["box"]
        detail = it.get("detail", "")
        pts = [(1.0, x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)) for fx in (0.33, 0.5, 0.67) for fy in (0.33, 0.5, 0.67)]
        # Track B backward from end for all boxes (sees dragged/fumbled vs stationary/arrived in B)
        if "removed / missing" not in detail:
            start_b = len(q_b)
            q_b.extend(pts)
            map_b[k] = list(range(start_b, len(q_b)))
        # Also track A backward from end when B didn't change / removed / didn't place here (sees A placing/clearing it!)
        if ("did not change in B" in detail or "not placed here in B" in detail or "removed / missing" in detail) and fa is not None:
            start_a = len(q_a)
            q_a.extend(pts)
            map_a[k] = list(range(start_a, len(q_a)))

    tr_b = track_points(fb, q_b, rob=rb, max_frames=max_frames, model_pair=model_pair) if q_b else None
    tr_a = track_points(fa, q_a, rob=ra, max_frames=max_frames, model_pair=model_pair) if q_a else None

    out = [dict(it) for it in items]
    for k in obj_indices[:6]:
        it = out[k]
        st_b = summarize_box_tracks(tr_b, map_b[k], fps=fps) if (k in map_b and tr_b is not None) else None
        st_a = summarize_box_tracks(tr_a, map_a[k], fps=fps) if (k in map_a and tr_a is not None) else None
        if st_b is not None:
            nd, pl = st_b["net_disp"], st_b["path_len"]
            if nd >= 0.08 or pl >= 0.14:
                ox, oy = st_b["origin"]
                dx, dy = st_b["dest"]
                verb = "dragged/fumbled in B" if pl > nd + 0.10 else "tracked in B"
                t_txt = f" from B {st_b['moved_at_s']:.1f} s" if st_b["moved_at_s"] is not None else ""
                it["detail"] = (
                    f"{it.get('detail', '')} · {verb} ({ox:.2f},{oy:.2f})→({dx:.2f},{dy:.2f}), "
                    f"dist {nd:.2f} / path {pl:.2f}{t_txt}"
                )
                if len(st_b["polyline"]) >= 2:
                    it["track"] = st_b["polyline"]
            elif "appeared / left here" in it.get("detail", "") or "moved here" in it.get("detail", ""):
                if st_b["moved_at_s"] is not None:
                    it["detail"] = f"{it.get('detail', '')} · arrived/settled around B {st_b['moved_at_s']:.1f} s"
            elif st_a is not None and st_a["net_disp"] >= 0.08:
                t_txt = f" at A {st_a['moved_at_s']:.1f} s" if st_a["moved_at_s"] is not None else ""
                it["detail"] = f"{it.get('detail', '')} · A moved object here{t_txt} (dist {st_a['net_disp']:.2f}); B stationary"
            elif "not placed here in B" not in it.get("detail", ""):
                it["detail"] = f"{it.get('detail', '')} · tracked stationary in B (never cleared)"
        elif st_a is not None and (st_a["net_disp"] >= 0.08 or st_a["moved_at_s"] is not None):
            t_txt = f" at A {st_a['moved_at_s']:.1f} s" if st_a["moved_at_s"] is not None else ""
            it["detail"] = f"{it.get('detail', '')} · A moved object here{t_txt} (dist {st_a['net_disp']:.2f})"
    return out
