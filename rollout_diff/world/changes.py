"""Stage 2: changed world events between the start plate and the end plate of one video."""
import cv2
import numpy as np

from .config import *  # noqa: F401,F403
from .models import patch_tokens_reg
from .plates import build_plates


def _cell_lab_and_edges(img):
    """(H, W, 3) RGB -> (G, G, 3) Lab means and (G, G) normalized Sobel edge strength."""
    im448 = cv2.resize(img, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(im448, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(im448, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(gx, gy)
    lab_g = lab.reshape(G, 14, G, 14, 3).mean((1, 3))
    edge_g = edge.reshape(G, 14, G, 14).mean((1, 3))
    return lab_g, edge_g


def extract_world_changes(frames, use_robot_mask=True, change_model=None, plates=None, mix="model", mask_model=None):
    """Run -> clean world plates + DINOv2-reg change map + list of changed world events."""
    pl = plates if plates is not None else build_plates(frames, use_robot_mask=use_robot_mask, mask_model=mask_model)
    # Extract DINOv2-reg tokens for clean plates AND raw start/end frames in one single GPU batch
    F = patch_tokens_reg([pl["start_plate"], pl["end_plate"], pl["raw_start"], pl["raw_end"]])
    F0, F1, F_raw0, F_raw1 = F[0], F[1], F[2], F[3]

    lab0, edge0 = _cell_lab_and_edges(pl["start_plate"])
    lab1, edge1 = _cell_lab_and_edges(pl["end_plate"])

    d_feat = np.clip(1.0 - (F0 * F1).sum(-1), 0.0, 2.0)
    d_ab = np.linalg.norm(lab1[..., 1:] - lab0[..., 1:], axis=-1) / 30.0
    # Strong luminance contrast with a dead-zone of 38 Lab units:
    # ignores soft cast shadows (|dL| < 35) while catching neutral dark/white objects (e.g. black coffee in glass)
    d_L_strong = np.clip((np.abs(lab1[..., 0] - lab0[..., 0]) - 38.0) / 70.0, 0.0, 1.0)
    d_edge = np.abs(edge1 - edge0) * 3.0

    v448 = cv2.resize(pl["valid_world"].astype(np.float32), (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)
    valid_cell = v448.reshape(G, 14, G, 14).mean((1, 3)) >= 0.72

    # Robot-frequency cell map: dampens faint shadows/cable edges in zones where the robot frequently parked
    rc448 = cv2.resize(pl["robot_cov"], (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)
    rc_cell = rc448.reshape(G, 14, G, 14).mean((1, 3))

    score = np.maximum(np.maximum(d_feat, np.minimum(d_ab, 1.0)), d_L_strong)
    # Shadow suppression: low chroma, low strong-L, low edge, modest DINOv2 -> shadow/glare
    shadow_like = (d_feat < 0.36) & (d_ab < 0.25) & (d_L_strong < 0.15) & (d_edge < 0.24)
    score = np.where(shadow_like, score * 0.25, score)
    # Near frequently-visited robot zone: require stronger photometric or semantic evidence (kills faint arm halos)
    arm_halo = (rc_cell > 0.22) & (d_ab < 0.28) & (d_L_strong < 0.22) & (d_feat < 0.62)
    score = np.where(arm_halo, score * 0.35, score)
    seed_thr, grow_thr = CELL_SEED_THR, CELL_GROW_THR
    if change_model is not None:            # a trained start-vs-end change map replaces or joins the hand-made one
        m4 = np.asarray(change_model(pl["start_plate"], pl["end_plate"]), np.float32)
        if mix == "model":
            score, (seed_thr, grow_thr) = m4, (M4_SEED_THR, M4_GROW_THR)
        elif mix == "min":                  # both must see a change
            score = np.minimum(score, m4)
        elif mix == "mean":
            score = (score + m4) / 2
        elif mix == "max":                  # either one is enough
            score, (seed_thr, grow_thr) = np.maximum(score, m4), (M4_SEED_THR, M4_GROW_THR)
        else:
            raise ValueError(f"mix must be model, min, mean or max, not {mix!r}")
    score = np.where(valid_cell, score, 0.0).astype(np.float32)

    grow = (score >= grow_thr).astype(np.uint8)
    n_cc, cc_lab = cv2.connectedComponents(grow, connectivity=8)

    events = []
    k_ring = np.ones((5, 5), np.uint8)
    for ci in range(1, n_cc):
        comp = (cc_lab == ci)
        peak = float(score[comp].max())
        n_cells = int(comp.sum())
        mass = float(score[comp].sum())
        if peak < seed_thr:
            continue
        if not ((peak >= MIN_EVENT_PEAK and mass >= MIN_EVENT_MASS and n_cells >= 4) or
                (peak >= SMALL_HIGH_PEAK and n_cells >= 3 and mass >= 1.3)):
            continue
        ys, xs = np.nonzero(comp)
        on_edge = (ys.min() == 0) or (ys.max() == G - 1) or (xs.min() == 0) or (xs.max() == G - 1)
        # Drop tiny border jitter (<=5c) or robot-base corners touching the outer frame border,
        # while NEVER dropping a real bright object (e.g. cube on turntable edge) away from the robot base.
        if on_edge and (n_cells <= 5 or (float(rc_cell[comp].mean()) > 0.25 and n_cells <= 20)):
            continue

        ring = (cv2.dilate(comp.astype(np.uint8), k_ring, iterations=1) > 0) & (~comp) & valid_cell & (score < grow_thr)
        if not ring.any():
            ring = (cv2.dilate(comp.astype(np.uint8), k_ring, iterations=2) > 0) & (~comp) & valid_cell

        def _norm_mean(feat_grid, mask):
            v = feat_grid[mask].mean(0)
            return v / max(float(np.linalg.norm(v)), 1e-8)

        f_start = _norm_mean(F0, comp)
        f_end = _norm_mean(F1, comp)
        f_ring = _norm_mean(F1, ring) if ring.any() else f_start.copy()

        bg_start = float(1.0 - np.dot(f_start, f_ring))
        bg_end = float(1.0 - np.dot(f_end, f_ring))
        if bg_end - bg_start > 0.18:
            role = "APPEARED"
        elif bg_start - bg_end > 0.18:
            role = "VANISHED"
        else:
            role = "ALTERED"

        w_sc = score[comp]
        cx = float((xs * w_sc).sum() / max(w_sc.sum(), 1e-6) + 0.5) / G
        cy = float((ys * w_sc).sum() / max(w_sc.sum(), 1e-6) + 0.5) / G
        box = [round(float(xs.min()) / G, 4), round(float(ys.min()) / G, 4),
               round(float(xs.max() + 1) / G, 4), round(float(ys.max() + 1) / G, 4)]

        events.append(dict(
            role=role,
            f_start=f_start,
            f_end=f_end,
            f_ring=f_ring,
            ab_start=lab0[comp, 1:].mean(0),
            ab_end=lab1[comp, 1:].mean(0),
            d_ab=float(d_ab[comp].mean()),
            d_ab_max=float(d_ab[comp].max()),
            d_L=float(np.abs(lab1[comp, 0] - lab0[comp, 0]).mean()),
            bg_start=bg_start,
            bg_end=bg_end,
            cx=cx,
            cy=cy,
            n_cells=n_cells,
            area=n_cells / float(G * G),
            peak=peak,
            mass=mass,
            box=box,
            mask=comp,
            F0_cells=F0[comp],
            F1_cells=F1[comp],
        ))

    events.sort(key=lambda e: -e["mass"])
    return dict(
        plates=pl,
        score_map=score,
        valid_cell=valid_cell,
        F0=F0,
        F1=F1,
        F_raw0=F_raw0,
        F_raw1=F_raw1,
        lab0=lab0.astype(np.float16),
        lab1=lab1.astype(np.float16),
        events=events,
    )
