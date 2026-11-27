"""Stage 3: blind one-to-one matching of run A's world changes with run B's."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import *  # noqa: F401,F403


def _pair_cost(a, b):
    """Task-agnostic match cost between change event `a` (Policy A) and `b` (Policy B)."""
    d_ring = float(1.0 - np.dot(a["f_ring"], b["f_ring"]))
    d_start = float(1.0 - np.dot(a["f_start"], b["f_start"]))
    d_end = float(1.0 - np.dot(a["f_end"], b["f_end"]))
    d_trans = 0.5 * (d_start + d_end)
    d_size = abs(float(np.log((a["n_cells"] + 3.0) / (b["n_cells"] + 3.0))))
    d_pos = float(np.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]))
    d_chroma = abs(a["d_ab"] - b["d_ab"])
    if {a["role"], b["role"]} == {"APPEARED", "VANISHED"}:
        role_pen = 0.90
    elif a["role"] != b["role"]:
        role_pen = 0.15
    else:
        role_pen = 0.0
    cost = 1.05 * d_ring + 1.10 * d_trans + 0.30 * d_size + 0.65 * d_pos + 0.50 * d_chroma + role_pen
    return cost, dict(d_ring=d_ring, d_start=d_start, d_end=d_end, d_trans=d_trans,
                      d_size=d_size, d_pos=d_pos, d_chroma=d_chroma, role_pen=role_pen)


def _novel_excess(big, small):
    """Check if a larger matched blob contains genuinely NOVEL end appearance (e.g. a spill or mess)
    rather than merely the same object shifted a bit further (whose union footprint only shows the
    same object + clean table). Uses cell-to-cell max similarity against the partner's end cells,
    the blob's own start cells, and its surrounding clean surface ring. Returns (n_novel_cells, box, mask)."""
    sim_small = (big["F1_cells"] @ small["F1_cells"].T).max(1)
    sim_self0 = (big["F1_cells"] @ big["F0_cells"].T).max(1)
    sim_ring = big["F1_cells"] @ big["f_ring"]
    best_known = np.maximum(np.maximum(sim_small, sim_self0), sim_ring)
    novel = best_known < 0.72
    n_novel = int(novel.sum())
    ys, xs = np.nonzero(big["mask"])
    nov_mask = np.zeros((G, G), dtype=bool)
    if n_novel > 0:
        nov_mask[ys[novel], xs[novel]] = True
        # Keep the largest connected novel component so 1-2 stray cells on another object never stretch the box
        n_cc, cc_lab, stats, _ = cv2.connectedComponentsWithStats(nov_mask.astype(np.uint8), connectivity=8)
        if n_cc > 1:
            best_ci = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            nov_mask = (cc_lab == best_ci)
        wys, wxs = np.nonzero(nov_mask)
    else:
        k = max(1, len(sim_small) - small["n_cells"])
        worst = np.argsort(best_known)[:k]
        wxs, wys = xs[worst], ys[worst]
        nov_mask[wys, wxs] = True
    box = [round(float(wxs.min()) / G, 4), round(float(wys.min()) / G, 4),
           round(float(wxs.max() + 1) / G, 4), round(float(wys.max() + 1) / G, 4)]
    return n_novel, box, nov_mask


def _achieved_in_raw_end(ev, w_other, rad=3):
    """Cross-check guard against two harmless false-alarm sources on unmatched events:
      1. VANISHED start-position setup differences: an object (or arm at t=0) started at `mask` in
         one run and was cleared, while the other run ALREADY ended with that same cleared surface
         (not the original object) because the object simply started elsewhere.
      2. Gripper-occluded placed objects: the robot parked right next to a placed object in the
         other video (e.g. a spoon dropped inside a box while the gripper stays above it), so
         `end_plate` stepped back to an earlier empty frame even though `raw_end` clearly shows it."""
    F_r0 = w_other.get("F_raw0")
    F_r1 = w_other.get("F_raw1")
    if ev["role"] == "VANISHED":
        F_o1 = w_other.get("F1")
        if F_o1 is None:
            F_o1 = F_r1
        if F_o1 is None:
            return False
        m = ev["mask"]
        med_cleared = float(np.median((ev["F1_cells"] * F_o1[m]).sum(-1)))
        med_object = float(np.median((ev["F0_cells"] * F_o1[m]).sum(-1)))
        return med_cleared >= 0.78 and (med_cleared - med_object) >= 0.12
    if F_r0 is None or F_r1 is None:
        return False
    win = cv2.dilate(ev["mask"].astype(np.uint8), np.ones((2 * rad + 1, 2 * rad + 1), np.uint8), iterations=1) > 0
    if not win.any():
        return False
    sim_end = (ev["F1_cells"] @ F_r1[win].T).max(1)
    sim_start = (ev["F1_cells"] @ F_r0[win].T).max(1)
    med_end = float(np.median(sim_end))
    med_start = float(np.median(sim_start))
    # Strongly present in the other run's final frame (either visually identical >=0.84,
    # or strong match >=0.74 that genuinely appeared relative to start)
    return med_end >= 0.84 or (med_end >= 0.74 and (med_end - med_start) >= 0.08)


def match_world_changes(wa, wb, known_b=()):
    """Compare Policy A's world changes vs Policy B's blindly (1-vs-1, zero calibration runs).
    known_b: indices of B's changes that another good run also made; they are never reported as EXTRA CHANGE."""
    # Guard against comparing two videos from completely different rooms/cameras (e.g. multi-desk datasets):
    # pixel-aligned world diffing requires a shared fixed camera; warn cleanly instead of projecting bogus heatmaps.
    Fa0, Fb0 = wa.get("F0"), wb.get("F0")
    if Fa0 is not None and Fb0 is not None:
        both_v = wa["valid_cell"] & wb["valid_cell"]
        if int(both_v.sum()) >= 32:
            scene_sim = float(np.median((Fa0[both_v] * Fb0[both_v]).sum(-1)))
            if scene_sim < 0.50:
                return dict(
                    findings=[dict(
                        kind="SETUP DIFF",
                        score=round(1.0 - scene_sim, 2),
                        box=None,
                        info=True,
                        detail=f"different camera viewpoint or room between A and B "
                               f"(scene similarity {scene_sim:.2f} < 0.50) — world-diff requires a shared fixed camera",
                    )],
                    flagged=False,
                    score=0.0,
                    heat_end=np.zeros((G, G), np.float32),
                    matched=[],
                    scene_sim=scene_sim,
                )

    ea, eb = wa["events"], wb["events"]
    na, nb = len(ea), len(eb)
    findings = []
    matched = []
    used_a, used_b = set(), set()

    if na > 0 and nb > 0:
        C = np.zeros((na, nb), np.float32)
        meta = {}
        for i, a in enumerate(ea):
            for j, b in enumerate(eb):
                c, d = _pair_cost(a, b)
                C[i, j] = c
                meta[(i, j)] = d
        ri, cj = linear_sum_assignment(C)
        for i, j in zip(ri, cj):
            c = float(C[i, j])
            d = meta[(i, j)]
            # Reject false matches between visually unrelated outcomes (e.g. brown spill vs clear pitcher)
            if c <= MATCH_MAX_COST and d["d_end"] <= END_APPEAR_MAX:
                used_a.add(i)
                used_b.add(j)
                matched.append((i, j, c, d))

    heat_end = np.zeros((G, G), np.float32)
    for i, j, c, d in matched:
        a, b = ea[i], eb[j]
        ratio_ba = b["n_cells"] / max(a["n_cells"], 1)
        ratio_ab = a["n_cells"] / max(b["n_cells"], 1)
        excess_ba = b["n_cells"] - a["n_cells"]
        excess_ab = a["n_cells"] - b["n_cells"]
        # Always run fast cell-to-cell novelty check on matched blobs (>=12 cells):
        # catches a spill/mess merged into an object even when total area ratio is <2x (e.g. 89c vs 47c),
        # while staying 0-1 novel cells on cleanly shifted objects (e.g. moved pitchers).
        n_nov_b, box_nov_b, mask_nov_b = _novel_excess(b, a) if b["n_cells"] >= 12 else (0, b["box"], b["mask"])
        n_nov_a, box_nov_a, mask_nov_a = _novel_excess(a, b) if (ratio_ab >= AREA_EXPAND_RATIO and excess_ab >= MIN_EXCESS_CELLS) else (0, a["box"], a["mask"])

        if d["d_ring"] > RING_DIFF_THR or (d["d_pos"] > FAR_SHIFT_THR and d["d_ring"] > 0.25):
            sev = round(max(d["d_ring"] / RING_DIFF_THR, d["d_pos"] / FAR_SHIFT_THR), 2)
            findings.append(dict(
                kind="WRONG PLACE",
                score=sev,
                box=b["box"],
                box_a=a["box"],
                mask_b=b["mask"],
                info=False,
                detail=f"similar change ({b['role'].lower()}) landed on a different surface/place "
                       f"(shift {d['d_pos']*100:.0f}%, surface diff {d['d_ring']:.2f})",
                metrics=d,
            ))
            heat_end = np.maximum(heat_end, np.where(b["mask"], wb["score_map"], 0.0))
        elif n_nov_b >= 10 or (
            b["d_ab"] - a["d_ab"] > CHROMA_DELTA_MAX and b["d_ab_max"] > 0.55 and b["n_cells"] >= 12
        ):
            use_nov = n_nov_b >= 10
            ebox = box_nov_b if use_nov else b["box"]
            emask = mask_nov_b if use_nov else b["mask"]
            sev = round(min(2.0, max(n_nov_b / 10.0, (b["d_ab"] - a["d_ab"]) / CHROMA_DELTA_MAX)), 2)
            findings.append(dict(
                kind="EXTRA CHANGE",
                score=sev,
                box=ebox,
                box_a=a["box"],
                mask_b=emask,
                info=False,
                detail=f"novel extra end appearance in B ({n_nov_b} novel cells, chroma delta +{b['d_ab'] - a['d_ab']:.2f})",
                metrics=d,
            ))
            heat_end = np.maximum(heat_end, np.where(emask, wb["score_map"], 0.0))
        elif n_nov_a >= 10:
            sev = round(min(2.0, n_nov_a / 10.0), 2)
            findings.append(dict(
                kind="MISSING OUTCOME",
                score=sev,
                box=box_nov_a,
                box_a=a["box"],
                mask_a=mask_nov_a,
                info=False,
                detail=f"novel outcome region in A ({n_nov_a} cells) missing in B",
                metrics=d,
            ))
            heat_end = np.maximum(heat_end, np.where(mask_nov_a, wa["score_map"], 0.0))
        elif d["d_pos"] >= SHIFT_INFO_THR:
            findings.append(dict(
                kind="SAME OUTCOME",
                score=round(d["d_pos"], 2),
                box=b["box"],
                box_a=a["box"],
                mask_b=b["mask"],
                info=True,
                detail=f"same {b['role'].lower()} change matched across A and B (shifted {d['d_pos']*100:.0f}%)",
                metrics=d,
            ))

    for i, a in enumerate(ea):
        if i in used_a:
            continue
        obs_in_b = float(wb["valid_cell"][a["mask"]].mean())
        if obs_in_b < 0.40:
            continue
        if _achieved_in_raw_end(a, wb):
            if a["role"] != "VANISHED":
                findings.append(dict(
                    kind="SAME OUTCOME",
                    score=0.0,
                    box=a["box"],
                    box_a=a["box"],
                    info=True,
                    detail="outcome confirmed in B's final frame near parked gripper",
                ))
            continue
        sev = round(float(a["peak"]), 2)
        findings.append(dict(
            kind="MISSING OUTCOME",
            score=sev,
            box=a["box"],
            box_a=a["box"],
            mask_a=a["mask"],
            info=False,
            detail=f"world change in A ({a['role'].lower()}, {a['n_cells']} cells) did not happen in B",
        ))
        heat_end = np.maximum(heat_end, np.where(a["mask"], wa["score_map"], 0.0))

    for j, b in enumerate(eb):
        if j in used_b or j in known_b:
            continue
        obs_in_a = float(wa["valid_cell"][b["mask"]].mean())
        if obs_in_a < 0.40:
            continue
        if _achieved_in_raw_end(b, wa):
            if b["role"] != "VANISHED":
                findings.append(dict(
                    kind="SAME OUTCOME",
                    score=0.0,
                    box=b["box"],
                    box_a=b["box"],
                    info=True,
                    detail="outcome confirmed in A's final frame near parked gripper",
                ))
            continue
        sev = round(float(b["peak"]), 2)
        findings.append(dict(
            kind="EXTRA CHANGE",
            score=sev,
            box=b["box"],
            box_a=b["box"],
            mask_b=b["mask"],
            info=False,
            detail=f"extra world change in B ({b['role'].lower()}, {b['n_cells']} cells) absent in A",
        ))
        heat_end = np.maximum(heat_end, np.where(b["mask"], wb["score_map"], 0.0))

    real = [f for f in findings if not f.get("info")]
    real.sort(key=lambda x: -x["score"])
    infos = [f for f in findings if f.get("info")]
    all_f = real + infos
    return dict(
        findings=all_f,
        flagged=len(real) > 0,
        score=float(real[0]["score"]) if real else 0.0,
        heat_end=heat_end,
        matched=matched,
    )


FIXED_CELL_REF_EM_MAX = 0.32  # fixed-cell gate: good refs' pairwise emergent end-plate diff max must stay <= this
FIXED_CELL_EM_THR = 0.25      # candidate emergent end-plate 3x3 peak (with +-1-cell shift tolerance)
FIXED_CELL_EXC_THR = 0.16     # excess over the good refs' own per-cell end-plate variation at that spot


def _tol_diff_map(Fa, Fb, rad=1):
    """Per-cell min cosine distance 1 - max_{dy,dx in [-rad,rad]} dot(Fb[y,x], Fa[y+dy,x+dx])."""
    h, w = Fa.shape[:2]
    best = np.full((h, w), -1.0, np.float32)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            y0a, y1a = max(0, dy), min(h, h + dy)
            x0a, x1a = max(0, dx), min(w, w + dx)
            y0b, y1b = max(0, -dy), min(h, h - dy)
            x0b, x1b = max(0, -dx), min(w, w - dx)
            s = (Fb[y0b:y1b, x0b:x1b] * Fa[y0a:y1a, x0a:x1a]).sum(-1)
            best[y0b:y1b, x0b:x1b] = np.maximum(best[y0b:y1b, x0b:x1b], s)
    return np.clip(1.0 - best, 0.0, 2.0)


def _box3_smooth(diff_map, valid):
    """3x3 box-smoothed diff map over valid cells (requires >=5/9 valid neighbors to reject border specks)."""
    vf = valid.astype(np.float32)
    num = cv2.boxFilter(np.where(valid, diff_map, 0.0).astype(np.float32), -1, (3, 3), normalize=False)
    den = cv2.boxFilter(vf, -1, (3, 3), normalize=False)
    ok = (den >= 5.0) & valid
    if not ok.any():
        return np.zeros_like(diff_map, np.float32), 0.0
    sm = np.where(ok, num / np.maximum(den, 1.0), 0.0).astype(np.float32)
    return sm, float(sm[ok].max())


def _emergent_end_map(wa, wb, rad=1):
    """Per-cell emergent end-plate difference: how much more end plates differ (with +-1-cell shift tolerance)
    than start plates did — discounts harmless initial scene clutter while catching wrong end poses/stacking."""
    d1t = _tol_diff_map(wa["F1"], wb["F1"], rad=rad)
    d0 = 1.0 - (wa["F0"] * wb["F0"]).sum(-1)
    return np.maximum(0.0, d1t - d0)


def _fixed_cell_end_check(w_refs, wb):
    """Gated direct robot-free end-plate check for fixed-outcome cells (requires >=2 good refs).

    Measures pairwise emergent end-plate variation across the good refs themselves (`ref_em_max`, plus a
    per-cell baseline map `ref_cell_max`). If `ref_em_max <= FIXED_CELL_REF_EM_MAX`, the task has a tight,
    repeatable end state and B's robot-free end plate is compared directly against all refs to catch subtle
    in-place pose/stacking failures (e.g. flat-stacked plates). Otherwise stays completely off (0 extra FPs).
    """
    if len(w_refs) < 2:
        return None
    for w in list(w_refs) + [wb]:
        if w.get("F0") is None or w.get("F1") is None or w.get("valid_cell") is None:
            return None

    h, w_g = wb["F1"].shape[:2]
    ref_cell_max = np.zeros((h, w_g), np.float32)
    ref_peaks = []
    for i in range(len(w_refs)):
        for j in range(len(w_refs)):
            if i == j:
                continue
            v = w_refs[i]["valid_cell"] & w_refs[j]["valid_cell"]
            if int(v.sum()) < 32:
                return None
            sm, mx = _box3_smooth(_emergent_end_map(w_refs[i], w_refs[j]), v)
            ref_peaks.append(mx)
            ref_cell_max = np.maximum(ref_cell_max, sm)

    if not ref_peaks or max(ref_peaks) > FIXED_CELL_REF_EM_MAX:
        return None

    shared_v = wb["valid_cell"].copy()
    for wr in w_refs:
        shared_v &= wr["valid_cell"]
    if int(shared_v.sum()) < 32:
        return None

    em_min = np.minimum.reduce([_emergent_end_map(wr, wb) for wr in w_refs])
    sm, _ = _box3_smooth(em_min, shared_v)
    exc = np.maximum(0.0, sm - ref_cell_max) * shared_v.astype(np.float32)

    seed = (sm >= FIXED_CELL_EM_THR) & (exc >= FIXED_CELL_EXC_THR) & shared_v
    if not seed.any():
        return None

    grow = (sm >= 0.80 * FIXED_CELL_EM_THR) & (exc >= 0.70 * FIXED_CELL_EXC_THR) & shared_v
    n_cc, cc_lab = cv2.connectedComponents(grow.astype(np.uint8), connectivity=8)
    findings = []
    heat = np.zeros((h, w_g), np.float32)
    for ci in range(1, n_cc):
        cm = (cc_lab == ci)
        if not (cm & seed).any():
            continue
        ys, xs = np.nonzero(cm)
        pk_em = float(sm[cm].max())
        pk_exc = float(exc[cm].max())
        sev = round(min(2.0, max(pk_em / FIXED_CELL_EM_THR, pk_exc / FIXED_CELL_EXC_THR)), 2)
        box = [round(float(xs.min()) / w_g, 4), round(float(ys.min()) / h, 4),
               round(float(xs.max() + 1) / w_g, 4), round(float(ys.max() + 1) / h, 4)]
        findings.append(dict(
            kind="END DIFF",
            score=sev,
            box=box,
            box_a=box,
            mask_b=cm,
            info=False,
            detail=f"end plate differs from good runs in a fixed-outcome cell "
                   f"(emergent diff {pk_em:.2f}, +{pk_exc:.2f} over ref spread)",
        ))
        heat = np.maximum(heat, np.where(cm, np.clip(sm * 2.0, 0.0, 1.0), 0.0))

    if not findings:
        return None
    findings.sort(key=lambda x: -x["score"])
    return findings[:2], heat


def match_with_refs(w_refs, wb, min_share=0.5, match_model=None):
    """B against one or more good runs. w_refs[0] is A. With more good runs:
      - an A change counts only if at least `min_share` of all good runs make it (drops one-off noise in A);
      - a B change is EXTRA only if no good run makes it.
    When `match_model` (an optional Stage 3 matcher callable) is provided, replaces the hand-made matching rules after the SETUP DIFF check.
    On tight fixed-outcome cells (>=2 good refs), adds a gated direct end-plate check to catch in-place pose/stacking diffs."""
    wa, others = w_refs[0], list(w_refs[1:])
    if match_model is not None:
        Fa0, Fb0 = wa.get("F0"), wb.get("F0")
        if Fa0 is not None and Fb0 is not None:
            both_v = wa["valid_cell"] & wb["valid_cell"]
            if int(both_v.sum()) >= 32:
                scene_sim = float(np.median((Fa0[both_v] * Fb0[both_v]).sum(-1)))
                if scene_sim < 0.50:
                    return dict(
                        findings=[dict(
                            kind="SETUP DIFF",
                            score=round(1.0 - scene_sim, 2),
                            box=None,
                            info=True,
                            detail=f"different camera viewpoint or room between A and B "
                                   f"(scene similarity {scene_sim:.2f} < 0.50) — world-diff requires a shared fixed camera",
                        )],
                        flagged=False,
                        score=0.0,
                        heat_end=np.zeros((G, G), np.float32),
                        matched=[],
                        scene_sim=scene_sim,
                        events_a=wa["events"],
                    )
        res = match_model(w_refs, wb)
        res.setdefault("events_a", wa["events"])
    elif not others:
        return dict(match_world_changes(wa, wb), events_a=wa["events"])
    else:
        seen = np.ones(len(wa["events"]))
        for wo in others:
            for i, _, _, _ in match_world_changes(wa, wo)["matched"]:
                seen[i] += 1
        keep = [e for e, s in zip(wa["events"], seen) if s >= min_share * len(w_refs)]
        known = {j for wo in others for _, j, _, _ in match_world_changes(wo, wb)["matched"]}
        res = match_world_changes(dict(wa, events=keep), wb, known_b=known)
        res["dropped_a"] = len(wa["events"]) - len(keep)
        res["events_a"] = keep                       # res["matched"] indexes these, not wa["events"]

    # Gated fixed-cell end-plate check: runs only when not already flagged and scene is a shared fixed camera
    is_setup_diff = any(f.get("kind") == "SETUP DIFF" for f in res.get("findings", []))
    if not res.get("flagged") and not is_setup_diff and len(w_refs) >= 2:
        fc = _fixed_cell_end_check(w_refs, wb)
        if fc is not None:
            fc_findings, fc_heat = fc
            res["findings"] = fc_findings + list(res.get("findings", []))
            res["flagged"] = True
            res["score"] = max(float(res.get("score", 0.0)), float(fc_findings[0]["score"]))
            res["heat_end"] = np.maximum(res["heat_end"], fc_heat)
    return res
