"""Unit tests for ROI-aware smart object checks, pose logic, adaptive stride, and task discovery."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from rollout_diff import objlog as O


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def _make_obj(b0, end, feat, end_feat=None, shape=1.0, elong=1.2, moved=True, lost=False,
              held=False, arm_cover=0.0, area_ratio=1.0, score=0.9, track_len=20, src="fwd"):
    return dict(
        src=src,
        feat=_unit(feat),
        end_feat=_unit(end_feat if end_feat is not None else feat),
        colour="red",
        b0=b0,
        moved=moved,
        f_move=10,
        end=end,
        lost=lost,
        f_lost=25 if lost else None,
        held=held,
        arm_cover=arm_cover,
        area_ratio=area_ratio,
        shape=shape,
        elong=elong,
        score=score,
        track_len=track_len,
        path=[list(O.ctr(b0 or end)), list(O.ctr(end))],
    )


def _make_log(objs):
    return dict(objects=objs, n=100, fps=10, hw=[240, 320])


def _zone_mask(r0, r1, c0, c1, g=32):
    z = np.zeros((g, g), dtype=bool)
    z[r0:r1, c0:c1] = True
    return z


def test_roi_placement_and_occluded_pose_pass():
    # Zone 0 covers x in [0.5, 0.9], y in [0.3, 0.8] (dish rack)
    zones = np.stack([_zone_mask(10, 26, 16, 29)])
    f_cup = [1.0, 0.0, 0.0, 0.0]
    ef_up = [0.0, 1.0, 0.0, 0.0]
    logs = [
        _make_log([_make_obj([0.10, 0.50, 0.18, 0.60], [0.58 + 0.02 * i, 0.50, 0.66 + 0.02 * i, 0.60],
                             f_cup, end_feat=ef_up, shape=1.05, elong=1.1)])
        for i in range(4)
    ]
    taught = O.teach_objects(logs, zones=zones)
    assert taught["objects"][0]["zone_id"] == 0

    # 1) Lands in another valid slot inside zone 0 (farther than tight LOO bar, still in ROI) -> PASS
    log_slot = _make_log([_make_obj([0.10, 0.50, 0.18, 0.60], [0.78, 0.68, 0.86, 0.78],
                                    f_cup, end_feat=ef_up, shape=1.0, elong=1.1)])
    cl = O.check_objects(taught, log_slot, zones=zones, zone_failed=set())
    assert [c for c in cl if c["type"] == "failure"] == []

    # 2) Occluded red cup rim inside passing zone 0 (shape=0.48, area_ratio=0.4) -> PASS (no WRONG POSE)
    log_rim = _make_log([_make_obj([0.10, 0.50, 0.18, 0.60], [0.60, 0.52, 0.66, 0.55],
                                   f_cup, end_feat=[0.1, 0.2, 0.9, 0.0], shape=0.48, elong=2.1, area_ratio=0.4)])
    cl_rim = O.check_objects(taught, log_rim, zones=zones, zone_failed=set())
    assert cl_rim == []

    # 3) Completely outside zone 0 -> NOT PLACED failure
    log_miss = _make_log([_make_obj([0.10, 0.50, 0.18, 0.60], [0.15, 0.15, 0.23, 0.25],
                                    f_cup, end_feat=ef_up, shape=1.0, elong=1.1)])
    cl_miss = O.check_objects(taught, log_miss, zones=zones, zone_failed=set())
    assert any(c["kind"] == "NOT PLACED" and c["type"] == "failure" for c in cl_miss)


def test_slight_shift_is_difference_not_failure():
    # Tight 0-zone tabletop placements (like setting a fork on a placemat)
    f_fork = [0.0, 0.0, 1.0, 0.0]
    ef_fork = [0.0, 0.0, 0.0, 1.0]
    logs = [
        _make_log([_make_obj([0.10, 0.20, 0.14, 0.30], [0.50, 0.50, 0.54, 0.60],
                             f_fork, end_feat=ef_fork, shape=2.5, elong=2.5)])
        for _ in range(4)
    ]
    taught = O.teach_objects(logs, zones=None)
    bar = taught["objects"][0]["bar"]
    fail_bar = taught["objects"][0]["fail_bar"]
    assert bar >= O.PLACE_FLOOR
    assert fail_bar > bar

    # A few cm ahead (between bar and fail_bar) -> amber SLIGHT SHIFT (difference), NOT red failure
    shift = 0.5 * (bar + fail_bar)
    log_shift = _make_log([_make_obj([0.10, 0.20, 0.14, 0.30], [0.50, 0.50 + shift, 0.54, 0.60 + shift],
                                     f_fork, end_feat=ef_fork, shape=2.5, elong=2.5)])
    cl_shift = O.check_objects(taught, log_shift)
    assert [c["kind"] for c in cl_shift] == ["SLIGHT SHIFT"]
    assert cl_shift[0]["type"] == "difference"

    # Way off target (beyond fail_bar) -> red NOT PLACED failure
    far = fail_bar + 0.10
    log_far = _make_log([_make_obj([0.10, 0.20, 0.14, 0.30], [0.50, 0.50 + far, 0.54, 0.60 + far],
                                   f_fork, end_feat=ef_fork, shape=2.5, elong=2.5)])
    cl_far = O.check_objects(taught, log_far)
    assert any(c["kind"] == "NOT PLACED" and c["type"] == "failure" for c in cl_far)


def test_smart_wrong_pose_rotation_vs_real_flip():
    # Standing cup in 0-zone task
    f_cup = [1.0, 0.2, 0.0, 0.0]
    ef_stand = [0.0, 1.0, 0.0, 0.0]
    ef_tipped = [0.0, 0.0, 1.0, 0.0]
    logs = [
        _make_log([_make_obj([0.10, 0.50, 0.18, 0.62], [0.50, 0.50, 0.58, 0.64],
                             f_cup, end_feat=ef_stand, shape=1.5, elong=1.5)])
        for _ in range(4)
    ]
    taught = O.teach_objects(logs, zones=None)

    # 1) Mildly rotated/tilted (elong same, appearance ok, not flipped across 1.0) -> PASS
    log_tilt = _make_log([_make_obj([0.10, 0.50, 0.18, 0.62], [0.50, 0.50, 0.59, 0.61],
                                    f_cup, end_feat=ef_stand, shape=1.02, elong=1.55)])
    assert O.check_objects(taught, log_tilt) == []

    # 2) Genuinely knocked over on its side (flipped across 1.0 AND DINO end_feat dropped) -> WRONG POSE failure
    log_flip = _make_log([_make_obj([0.10, 0.50, 0.18, 0.62], [0.50, 0.50, 0.64, 0.58],
                                    f_cup, end_feat=ef_tipped, shape=0.58, elong=1.6)])
    cl_flip = O.check_objects(taught, log_flip)
    assert any(c["kind"] == "WRONG POSE" and c["type"] == "failure" for c in cl_flip)


def test_still_held_gated_by_target_roi():
    zones = np.stack([_zone_mask(10, 26, 16, 29)])
    f_obj = [0.2, 0.8, 0.0, 0.0]
    logs = [
        _make_log([_make_obj([0.10, 0.50, 0.18, 0.60], [0.60, 0.50, 0.68, 0.60], f_obj)])
        for _ in range(4)
    ]
    taught = O.teach_objects(logs, zones=zones)

    # Arm hovering over already-placed object in passing zone 0 -> NOT STILL HELD
    log_hover = _make_log([_make_obj([0.10, 0.50, 0.18, 0.60], [0.62, 0.52, 0.70, 0.62],
                                     f_obj, held=True, arm_cover=0.75)])
    assert [c for c in O.check_objects(taught, log_hover, zones=zones, zone_failed=set()) if c["type"] == "failure"] == []

    # Truly still held outside target zone -> STILL HELD failure
    log_held = _make_log([_make_obj([0.10, 0.50, 0.18, 0.60], [0.20, 0.20, 0.28, 0.30],
                                    f_obj, held=True, arm_cover=0.80)])
    cl_held = O.check_objects(taught, log_held, zones=zones, zone_failed=set())
    assert any(c["kind"] == "STILL HELD" and c["type"] == "failure" for c in cl_held)


def test_extra_anti_phantom_and_roi_gate():
    zones = np.stack([_zone_mask(10, 26, 16, 29)])
    f_obj = [0.5, 0.5, 0.0, 0.0]
    logs = [
        _make_log([_make_obj([0.10, 0.50, 0.18, 0.60], [0.60, 0.50, 0.68, 0.60], f_obj)])
        for _ in range(4)
    ]
    taught = O.teach_objects(logs, zones=zones)

    # Low-confidence phantom mask far away -> suppressed
    log_phantom = _make_log([_make_obj(None, [0.05, 0.05, 0.12, 0.12], f_obj, src="back", score=0.25, track_len=10)])
    assert O.check_objects(taught, log_phantom, zones=zones, zone_failed=set()) == []

    # Backward arrival inside passing zone 0 -> suppressed
    log_in_roi = _make_log([_make_obj(None, [0.70, 0.55, 0.78, 0.65], f_obj, src="back", score=0.90, track_len=15)])
    assert O.check_objects(taught, log_in_roi, zones=zones, zone_failed=set()) == []

    # High-confidence persistent object dropped far outside ROI -> EXTRA failure
    log_real_extra = _make_log([_make_obj(None, [0.05, 0.05, 0.12, 0.12], f_obj, src="back", score=0.90, track_len=15)])
    cl = O.check_objects(taught, log_real_extra, zones=zones, zone_failed=set())
    assert any(c["kind"] == "EXTRA" and c["type"] == "failure" for c in cl)


def test_adaptive_eff_step_and_rotation_invariant_elong():
    assert O._eff_step(100, step=2) == 2
    step_long = O._eff_step(600, step=2)
    idx = list(range(0, 600, step_long)) + ([599] if 599 % step_long else [])
    assert len(idx) <= O.MAX_TRACK_FRAMES + 2

    # Horizontal 60x12 bar vs 30-degree rotated 60x12 bar have ~same minAreaRect elongation
    m0 = np.zeros((160, 160), dtype=np.uint8)
    cv2.rectangle(m0, (50, 74), (110, 86), 1, -1)
    M = cv2.getRotationMatrix2D((80, 80), 30, 1.0)
    m30 = cv2.warpAffine(m0, M, (160, 160), flags=cv2.INTER_NEAREST)
    e0 = O._mask_elong(m0 > 0)
    e30 = O._mask_elong(m30 > 0)
    assert abs(e0 - e30) / max(e0, 1.0) < 0.15


def test_check_eval_discovers_blind_tasks():
    root = Path(__file__).resolve().parents[1]
    if not (root / "data/botfails/BotFails").is_dir():          # needs the downloaded benchmark videos (not in git)
        pytest.skip("benchmark videos not downloaded: data/ is not part of the repository")
    exp_dir = str(Path(__file__).resolve().parents[1] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    import check_eval as CE

    ts = CE.tasks()
    for name in ("cups", "dish", "groceries", "screws", "spin", "table", "veg"):
        assert name in ts
    if (Path(__file__).resolve().parents[1] / "data/blind_kapla/good").is_dir():
        assert "blind_kapla" in ts
        assert len(ts["blind_kapla"]["teach"]) == 6
        assert len(ts["blind_kapla"]["runs"]) == 11
    if (Path(__file__).resolve().parents[1] / "data/blind_glasses/good").is_dir():
        assert "blind_glasses" in ts
        assert len(ts["blind_glasses"]["teach"]) == 6
        assert len(ts["blind_glasses"]["runs"]) == 14


def test_id_switch_teleport_and_border_sliver_guards():
    zones = np.stack([_zone_mask(8, 20, 2, 12), _zone_mask(8, 20, 20, 30)])
    f_orange = [1.0, 0.0, 0.0, 0.0]
    f_choc = [0.0, 1.0, 0.0, 0.0]
    logs = [
        _make_log([
            _make_obj([0.48, 0.78, 0.54, 0.85], [0.18, 0.36, 0.26, 0.46], f_orange, score=0.92),
            _make_obj([0.42, 0.64, 0.50, 0.78], [0.68, 0.33, 0.76, 0.44], f_choc, score=0.95),
        ])
        for _ in range(4)
    ]
    taught = O.teach_objects(logs, zones=zones)

    # 1) SAM ID-switch: orange track teleports 0.85 across frame onto the chocolate bar in zone 2 -> suppressed
    o_sw = _make_obj([0.48, 0.78, 0.54, 0.85], [0.68, 0.33, 0.76, 0.44], f_orange, score=0.84)
    o_sw["path"] = [[0.51, 0.82], [0.51, 0.84], [0.73, 0.02], [0.72, 0.39]]
    o_ch = _make_obj([0.42, 0.64, 0.50, 0.78], [0.68, 0.33, 0.76, 0.44], f_choc, score=0.95)
    o_ch["path"] = [[0.46, 0.71], [0.58, 0.55], [0.72, 0.39]]
    cl_sw = O.check_objects(taught, _make_log([o_sw, o_ch]), zones=zones, zone_failed=set())
    assert [c for c in cl_sw if c["type"] == "failure"] == []

    # 2) Thin 2%-tall top-right corner border sliver as backward EXTRA -> suppressed
    o_edge = _make_obj(None, [0.948, 0.0, 1.0, 0.021], [0.0, 0.0, 1.0, 0.0], src="back", score=0.85, track_len=10)
    cl_edge = O.check_objects(taught, _make_log([o_edge]), zones=zones, zone_failed=set())
    assert cl_edge == []


def test_external_dropped_and_lost_not_moved_suppressed():
    zones = np.stack([_zone_mask(10, 22, 18, 28)])
    f_obj = [0.0, 0.0, 1.0, 0.0]
    logs = [
        _make_log([_make_obj([0.15, 0.60, 0.25, 0.72], [0.65, 0.45, 0.75, 0.57], f_obj)])
        for _ in range(4)
    ]
    taught = O.teach_objects(logs, zones=zones)

    # 1) Tracker lost outside a PASSING ROI (occlusion during carry) -> no hard DROPPED failure
    log_ext_lost = _make_log([_make_obj([0.15, 0.60, 0.25, 0.72], [0.30, 0.30, 0.40, 0.42], f_obj, lost=True)])
    assert [c for c in O.check_objects(taught, log_ext_lost, zones=zones, zone_failed=set()) if c["type"] == "failure"] == []

    # 1b) Smooth high-confidence track sliding off top edge while target ROI FAILED -> catches DROPPED
    o_fall = _make_obj([0.05, 0.08, 0.14, 0.20], [0.44, 0.0, 0.51, 0.04], f_obj, lost=True, score=0.95)
    o_fall["path"] = [[0.10, 0.14], [0.22, 0.10], [0.35, 0.06], [0.47, 0.02]]
    cl_fall = O.check_objects(taught, _make_log([o_fall]), zones=zones, zone_failed={0})
    assert any(c["kind"] == "DROPPED" and c["type"] == "failure" for c in cl_fall)

    # 1c) Object placed inside ANOTHER valid region -> labelled WRONG TARGET, not NOT PLACED or SLIGHT SHIFT
    zones2 = np.stack([_zone_mask(8, 20, 2, 12), _zone_mask(8, 20, 20, 30)])
    logs2 = [_make_log([_make_obj([0.45, 0.70, 0.55, 0.82], [0.70, 0.36, 0.80, 0.48], f_obj)]) for _ in range(4)]
    taught2 = O.teach_objects(logs2, zones=zones2)
    taught2["objects"][0]["bar"] = 0.30
    taught2["objects"][0]["fail_bar"] = 0.60  # even if d <= fail_bar, wrong region must still be WRONG TARGET!
    log_wrong_bin = _make_log([_make_obj([0.45, 0.70, 0.55, 0.82], [0.18, 0.36, 0.28, 0.48], f_obj)])
    cl_wb = O.check_objects(taught2, log_wrong_bin, zones=zones2, zone_failed=set())
    assert [c["kind"] for c in cl_wb if c["type"] == "failure"] == ["WRONG TARGET"]

    # 2) Lost INSIDE a failing ROI -> still reports DROPPED
    log_in_lost = _make_log([_make_obj([0.15, 0.60, 0.25, 0.72], [0.65, 0.45, 0.75, 0.57], f_obj, lost=True)])
    cl_in = O.check_objects(taught, log_in_lost, zones=zones, zone_failed={0})
    assert any(c["kind"] == "DROPPED" and c["type"] == "failure" for c in cl_in)

    # 3) moved=False AND lost=True (disappeared immediately on pickup) -> NOT a NOT MOVED failure
    log_lost_nm = _make_log([_make_obj([0.15, 0.60, 0.25, 0.72], [0.15, 0.60, 0.25, 0.72], f_obj, moved=False, lost=True, score=0.35)])
    assert O.check_objects(taught, log_lost_nm, zones=zones, zone_failed=set()) == []

    # 4) Truly unmoved high-confidence visible object -> STILL reports NOT MOVED
    log_real_nm = _make_log([_make_obj([0.15, 0.60, 0.25, 0.72], [0.15, 0.60, 0.25, 0.72], f_obj, moved=False, lost=False, score=0.92)])
    cl_nm = O.check_objects(taught, log_real_nm, zones=zones, zone_failed=set())
    assert any(c["kind"] == "NOT MOVED" and c["type"] == "failure" for c in cl_nm)


def test_dense_anchor_discovery_and_end_bar_cap():
    """With N=14 dense anchor positions (small LOO gap), anchor must still be learnt and end_bar capped <= 0.85."""
    g, d = 32, 8
    bg = _unit([1, 0, 0, 0, 0, 0, 0, 0])
    blue_cup = _unit([0, 1, 0, 0, 0, 0, 0, 0])
    stacked = _unit([0, 0.7, 0.7, 0, 0, 0, 0, 0])
    orange_cup = _unit([0, 0, 1, 0, 0, 0, 0, 0])
    ones = np.ones((g, g), dtype=bool)

    # 14 dense blue-cup locations spanning x in [0.22..0.52], y in [0.22..0.46]
    spots = [(0.22 + 0.05 * (i % 7), 0.22 + 0.12 * (i // 7)) for i in range(14)]
    logs = []
    for cx, cy in spots:
        S = np.tile(bg, (g, g, 1)).astype(np.float32)
        E = np.tile(bg, (g, g, 1)).astype(np.float32)
        r, c = int(cy * g), int(cx * g)
        S[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = blue_cup
        E[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = stacked
        end_b = [cx - 0.07, cy - 0.07, cx + 0.07, cy + 0.07]
        obj = _make_obj([0.35, 0.75, 0.49, 0.89], end_b, orange_cup, end_feat=stacked)
        logs.append(dict(objects=[obj], n=100, fps=10, hw=[240, 320], S=S, E=E, valid=ones))

    taught = O.teach_objects(logs, zones=None)
    p = taught["objects"][0]
    assert p["rel"] == "anchor"
    assert p["end_bar"] <= O.END_LOOK_CAP

    # Unstacked cup sitting 0.18 beside the blue cup -> red NOT PLACED (not demoted to SLIGHT SHIFT!)
    cx, cy = 0.45, 0.30
    S = np.tile(bg, (g, g, 1)).astype(np.float32)
    E = np.tile(bg, (g, g, 1)).astype(np.float32)
    r, c = int(cy * g), int(cx * g)
    S[r - 1:r + 2, c - 1:c + 2] = blue_cup
    E[r - 1:r + 2, c - 1:c + 2] = blue_cup
    miss_b = [cx - 0.18 - 0.07, cy - 0.07, cx - 0.18 + 0.07, cy + 0.07]
    cl_miss = O.check_objects(taught, dict(objects=[_make_obj([0.35, 0.75, 0.49, 0.89], miss_b, orange_cup)],
                                           n=100, fps=10, hw=[240, 320], S=S, E=E, valid=ones))
    assert any(c["kind"] == "NOT PLACED" and c["type"] == "failure" for c in cl_miss)


def test_structured_rel_inside_zone_catches_swapped_utensils():
    """Fork & knife with nearly identical start features (same mug) swapped inside one zone must still fail."""
    zones = np.stack([_zone_mask(10, 28, 10, 29)])  # single large table-setting zone
    f_plate = [1, 0, 0, 0, 0, 0]
    # Nearly identical start features (sticking out of the same mug), clearly distinct end features on table
    f_mug_a = [0, 1, 0.05, 0, 0, 0]
    f_mug_b = [0, 1, 0.0, 0.05, 0, 0]
    ef_knife = [0, 0, 0, 0, 1, 0]
    ef_fork = [0, 0, 0, 0, 0, 1]

    logs = []
    # Plate shifts across table by 0.16 so knife/fork learn tight rel = plate
    for dx in (-0.08, -0.02, 0.04, 0.08):
        px, py = 0.60 + dx, 0.56
        logs.append(_make_log([
            _make_obj([0.30, 0.20, 0.36, 0.36], [px - 0.08, py - 0.08, px + 0.08, py + 0.08], f_plate, end_feat=f_plate),
            _make_obj([0.90, 0.32, 0.94, 0.42], [px - 0.17, py - 0.06, px - 0.13, py + 0.06], f_mug_a, end_feat=ef_knife),
            _make_obj([0.91, 0.32, 0.95, 0.42], [px + 0.13, py - 0.06, px + 0.17, py + 0.06], f_mug_b, end_feat=ef_fork),
        ]))
    taught = O.teach_objects(logs, zones=zones)
    # Both utensils should learn tight rel = plate (id 0)
    assert taught["objects"][1]["rel"] == 0 and taught["objects"][2]["rel"] == 0

    # Swapped run: knife ended RIGHT, fork ended LEFT, both still inside zone 0 -> MUST FAIL!
    px, py = 0.58, 0.54
    log_swap = _make_log([
        _make_obj([0.30, 0.20, 0.36, 0.36], [px - 0.08, py - 0.08, px + 0.08, py + 0.08], f_plate, end_feat=f_plate),
        _make_obj([0.90, 0.32, 0.94, 0.42], [px + 0.13, py - 0.06, px + 0.17, py + 0.06], f_mug_b, end_feat=ef_knife),
        _make_obj([0.91, 0.32, 0.95, 0.42], [px - 0.17, py - 0.06, px - 0.13, py + 0.06], f_mug_a, end_feat=ef_fork),
    ])
    cl_swap = O.check_objects(taught, log_swap, zones=zones, zone_failed=set())
    not_placed = [c for c in cl_swap if c["kind"] == "NOT PLACED" and c["type"] == "failure"]
    assert len(not_placed) == 2


def test_low_score_and_arm_attached_masks_do_not_fire_not_placed():
    """Low-confidence tracker blobs and robot-arm attachments (held_ok=True) must never fire NOT PLACED."""
    zones = np.stack([_zone_mask(8, 22, 6, 14)])
    f_duck = [1.0, 0.0, 0.0, 0.0]
    f_cam = [0.0, 1.0, 0.0, 0.0]
    f_junk = [0.0, 0.0, 1.0, 0.0]

    logs = []
    for _ in range(4):
        o_duck = _make_obj([0.65, 0.30, 0.75, 0.40], [0.25, 0.35, 0.35, 0.45], f_duck, score=0.95)
        # Wrist camera / arm attachment covered by arm at end in good runs too (held=True)
        o_cam = _make_obj([0.48, 0.48, 0.56, 0.62], [0.48, 0.48, 0.56, 0.62], f_cam, moved=True, held=True, score=0.80)
        # Low-confidence garbage mask (score=0.10) should be ignored by teach_objects
        o_junk = _make_obj([0.55, 0.30, 0.78, 0.42], [0.50, 0.50, 0.60, 0.65], f_junk, moved=True, held=True, score=0.10)
        logs.append(_make_log([o_duck, o_cam, o_junk]))
    taught = O.teach_objects(logs, zones=zones)
    # Garbage score=0.10 mask must NOT become a taught prototype
    assert len(taught["objects"]) == 2

    # Test run: duck placed cleanly, arm attachment slightly shifted (still held=True), plus low-score blob -> PASS!
    o_duck_ok = _make_obj([0.65, 0.30, 0.75, 0.40], [0.25, 0.35, 0.35, 0.45], f_duck, score=0.95)
    o_cam_shift = _make_obj([0.48, 0.48, 0.56, 0.62], [0.50, 0.52, 0.58, 0.66], f_cam, moved=True, held=True, score=0.80)
    o_duck_junk = _make_obj([0.60, 0.30, 0.76, 0.42], [0.48, 0.47, 0.58, 0.63], f_duck, moved=True, held=True, score=0.10)
    cl_ok = O.check_objects(taught, _make_log([o_duck_ok, o_cam_shift, o_duck_junk]), zones=zones, zone_failed=set())
    assert [c for c in cl_ok if c["type"] == "failure"] == []

    # High-confidence missed duck sitting outside the bin -> STILL catches NOT PLACED!
    o_duck_miss = _make_obj([0.65, 0.30, 0.75, 0.40], [0.60, 0.70, 0.70, 0.80], f_duck, score=0.94)
    cl_miss = O.check_objects(taught, _make_log([o_duck_miss, o_cam_shift]), zones=zones, zone_failed=set())
    assert [c["kind"] for c in cl_miss if c["type"] == "failure"] == ["NOT PLACED"]
