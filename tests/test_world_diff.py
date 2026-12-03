"""Unit tests for rollout_diff.world_diff (fast, deterministic, no GPU / no model download)."""
import numpy as np

from rollout_diff import world_diff as wd
from rollout_diff.report import diff_badge, summary


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def _fake_event(role, f_start, f_end, f_ring, cx, cy, n_cells=16, peak=0.9, d_ab=0.1, d_ab_max=0.2,
                F0_cells=None, F1_cells=None):
    G = wd.G
    mask = np.zeros((G, G), dtype=bool)
    r0 = max(0, min(G - 4, int(round(cy * G)) - 2))
    c0 = max(0, min(G - 4, int(round(cx * G)) - 2))
    side = max(2, int(round(np.sqrt(n_cells))))
    mask[r0:min(G, r0 + side), c0:min(G, c0 + side)] = True
    actual = int(mask.sum())
    f0 = _unit(f_start)
    f1 = _unit(f_end)
    fr = _unit(f_ring)
    if F0_cells is None:
        F0_cells = np.repeat(f0[None], actual, axis=0)
    if F1_cells is None:
        F1_cells = np.repeat(f1[None], actual, axis=0)
    ys, xs = np.nonzero(mask)
    box = [round(float(xs.min()) / G, 4), round(float(ys.min()) / G, 4),
           round(float(xs.max() + 1) / G, 4), round(float(ys.max() + 1) / G, 4)]
    return dict(
        role=role, f_start=f0, f_end=f1, f_ring=fr,
        ab_start=np.zeros(2, np.float32), ab_end=np.zeros(2, np.float32),
        d_ab=d_ab, d_ab_max=d_ab_max, d_L=20.0,
        bg_start=0.1, bg_end=0.8, cx=cx, cy=cy,
        n_cells=actual, area=actual / float(G * G),
        peak=peak, mass=peak * actual, box=box, mask=mask,
        F0_cells=F0_cells, F1_cells=F1_cells,
    )


def _wrap(events):
    G = wd.G
    score_map = np.zeros((G, G), np.float32)
    for e in events:
        score_map[e["mask"]] = e["peak"]
    return dict(events=events, score_map=score_map, valid_cell=np.ones((G, G), dtype=bool))


def test_shifted_same_object_stays_quiet():
    """Same object placed ~10% aside on the SAME surface -> matched as SAME OUTCOME (not flagged)."""
    d = 32
    f_bg = np.eye(d, dtype=np.float32)[0]
    f_obj = np.eye(d, dtype=np.float32)[1]
    wa = _wrap([_fake_event("APPEARED", f_bg, f_obj, f_bg, cx=0.60, cy=0.35, n_cells=16)])
    wb = _wrap([_fake_event("APPEARED", f_bg, f_obj, f_bg, cx=0.70, cy=0.38, n_cells=16)])
    out = wd.match_world_changes(wa, wb)
    assert not out["flagged"]
    assert any(f["kind"] == "SAME OUTCOME" and f["info"] for f in out["findings"])


def test_missing_outcome_caught():
    """Empty basket (A placed object, B placed nothing) -> MISSING OUTCOME."""
    d = 32
    f_bg = np.eye(d, dtype=np.float32)[0]
    f_obj = np.eye(d, dtype=np.float32)[1]
    wa = _wrap([_fake_event("APPEARED", f_bg, f_obj, f_bg, cx=0.65, cy=0.30, n_cells=16)])
    wb = _wrap([])
    out = wd.match_world_changes(wa, wb)
    assert out["flagged"]
    assert out["findings"][0]["kind"] == "MISSING OUTCOME"


def test_wrong_place_different_surface():
    """Cube landed on wood table (f_wood) instead of black basket (f_basket) -> WRONG PLACE or EXTRA+MISSING."""
    d = 32
    f_basket = np.eye(d, dtype=np.float32)[0]
    f_wood = np.eye(d, dtype=np.float32)[2]
    f_cube = np.eye(d, dtype=np.float32)[1]
    wa = _wrap([_fake_event("APPEARED", f_basket, f_cube, f_basket, cx=0.65, cy=0.30, n_cells=16)])
    wb = _wrap([_fake_event("APPEARED", f_wood, f_cube, f_wood, cx=0.50, cy=0.75, n_cells=16)])
    out = wd.match_world_changes(wa, wb)
    assert out["flagged"]
    kinds = {f["kind"] for f in out["findings"] if not f.get("info")}
    assert kinds & {"WRONG PLACE", "EXTRA CHANGE", "MISSING OUTCOME"}


def test_moved_pitcher_vs_coffee_spill_novelty():
    """Moved pitcher (big union of known pitcher+table cells) stays quiet; novel spill cells trigger EXTRA CHANGE."""
    d = 32
    f_table = np.eye(d, dtype=np.float32)[0]
    f_pitch = np.eye(d, dtype=np.float32)[1]
    f_spill = np.eye(d, dtype=np.float32)[3]

    ea = _fake_event("ALTERED", f_table, f_pitch, f_table, cx=0.78, cy=0.72, n_cells=16)
    # Good moved pitcher: 49 cells, every cell is either pitcher or clean table -> 0 novel cells
    eb_good = _fake_event("ALTERED", f_table, f_pitch, f_table, cx=0.78, cy=0.72, n_cells=49)
    res_good = wd.match_world_changes(_wrap([ea]), _wrap([eb_good]))
    assert not res_good["flagged"]

    # Spill merged with pitcher: 20 cells of novel brown spill -> EXTRA CHANGE!
    eb_spill = _fake_event("ALTERED", f_table, f_pitch, f_table, cx=0.75, cy=0.72, n_cells=49)
    F1_sp = eb_spill["F1_cells"].copy()
    F1_sp[:20] = f_spill
    eb_spill["F1_cells"] = F1_sp
    res_spill = wd.match_world_changes(_wrap([ea]), _wrap([eb_spill]))
    assert res_spill["flagged"]
    assert res_spill["findings"][0]["kind"] == "EXTRA CHANGE"


def test_lab_white_balance_alignment():
    """Global Lab tint shift (green->pink auto-white-balance) is cancelled cleanly."""
    rng = np.random.default_rng(0)
    base = rng.integers(80, 170, size=(64, 64, 3), dtype=np.uint8)
    shifted = np.clip(base.astype(np.int16) + np.array([12, -8, 10]), 0, 255).astype(np.uint8)
    valid = np.ones((64, 64), dtype=bool)
    fixed = wd._normalize_lab_white_balance(base, shifted, valid)
    before_err = float(np.abs(base.astype(np.float32) - shifted.astype(np.float32)).mean())
    after_err = float(np.abs(base.astype(np.float32) - fixed.astype(np.float32)).mean())
    assert after_err < 0.4 * before_err


def test_raw_end_guard_prevents_gripper_occluded_fp():
    """If the spoon WAS placed in A's raw final frame (near a parked gripper that caused A's end_plate
    to miss it), the raw-end cross-check confirms the outcome and suppresses the false EXTRA CHANGE."""
    d = 32
    G = wd.G
    f_box = np.eye(d, dtype=np.float32)[0]
    f_spoon = np.eye(d, dtype=np.float32)[4]

    eb = _fake_event("APPEARED", f_box, f_spoon, f_box, cx=0.15, cy=0.85, n_cells=16)
    wb = _wrap([eb])

    # Policy A missed the spoon in end_plate (events=[]), BUT raw_start has empty box and raw_end HAS the spoon!
    F_raw0_a = np.broadcast_to(f_box, (G, G, d)).copy()
    F_raw1_a = np.broadcast_to(f_box, (G, G, d)).copy()
    F_raw1_a[eb["mask"]] = f_spoon
    wa_has_spoon = dict(_wrap([]), F_raw0=F_raw0_a, F_raw1=F_raw1_a)
    out_ok = wd.match_world_changes(wa_has_spoon, wb)
    assert not out_ok["flagged"]
    assert any(f["kind"] == "SAME OUTCOME" for f in out_ok["findings"])

    # Meanwhile if A's raw_end truly does NOT have the spoon (empty box), EXTRA CHANGE still fires!
    wa_empty = dict(_wrap([]), F_raw0=F_raw0_a, F_raw1=F_raw0_a.copy())
    out_fail = wd.match_world_changes(wa_empty, wb)
    assert out_fail["flagged"]
    assert out_fail["findings"][0]["kind"] == "EXTRA CHANGE"


def test_vanished_different_start_spot_is_quiet_but_unpicked_object_still_flags():
    """If an object started at spot X in A and was picked up (VANISHED -> clean table), and B already
    ends with clean table at spot X (because the object started elsewhere), stay QUIET.
    If B forgot to pick up the object so it is STILL sitting at spot X at the end, flag MISSING OUTCOME."""
    d = 32
    G = wd.G
    f_table = np.eye(d, dtype=np.float32)[0]
    f_spoon = np.eye(d, dtype=np.float32)[4]

    ea = _fake_event("VANISHED", f_spoon, f_table, f_table, cx=0.80, cy=0.60, n_cells=16)
    wa = _wrap([ea])

    # B ended with clean table at spot X (spoon started elsewhere and was placed elsewhere)
    F1_clear = np.broadcast_to(f_table, (G, G, d)).copy()
    wb_clear = dict(_wrap([]), F1=F1_clear)
    out_clear = wd.match_world_changes(wa, wb_clear)
    assert not out_clear["flagged"]

    # B forgot to pick up the spoon -> spoon STILL sits at spot X at the end -> MISSING OUTCOME!
    F1_left = np.broadcast_to(f_table, (G, G, d)).copy()
    F1_left[ea["mask"]] = f_spoon
    wb_left = dict(_wrap([]), F1=F1_left)
    out_left = wd.match_world_changes(wa, wb_left)
    assert out_left["flagged"]
    assert out_left["findings"][0]["kind"] == "MISSING OUTCOME"


def test_different_camera_or_room_emits_setup_diff_not_bogus_heatmap():
    """Two videos from completely different rooms/cameras emit an info-only SETUP DIFF with zero heatmap."""
    d = 32
    G = wd.G
    f_room_a = np.eye(d, dtype=np.float32)[0]
    f_room_b = np.eye(d, dtype=np.float32)[5]
    f_obj = np.eye(d, dtype=np.float32)[1]

    wa = dict(_wrap([_fake_event("APPEARED", f_room_a, f_obj, f_room_a, cx=0.5, cy=0.5)]),
              F0=np.broadcast_to(f_room_a, (G, G, d)).copy())
    wb = dict(_wrap([_fake_event("APPEARED", f_room_b, f_obj, f_room_b, cx=0.3, cy=0.4)]),
              F0=np.broadcast_to(f_room_b, (G, G, d)).copy())
    out = wd.match_world_changes(wa, wb)
    assert not out["flagged"]
    assert out["findings"][0]["kind"] == "SETUP DIFF"
    assert out["findings"][0]["info"] is True
    assert float(out["heat_end"].max()) == 0.0


def test_moving_wrist_camera_detected_cleanly_without_gpu():
    """Fixed camera with a moving local block scores near 0; panning wrist camera triggers SETUP DIFF."""
    rng = np.random.default_rng(42)
    # High-texture tabletop canvas
    canvas = rng.integers(40, 210, size=(280, 360, 3), dtype=np.uint8)
    for y in range(20, 260, 24):
        for x in range(20, 340, 24):
            canvas[y:y + 10, x:x + 10] = (230, 60, 60)

    # Fixed camera: static background with a moving black arm block
    fixed = []
    for k in range(12):
        fr = canvas[:180, :240].copy()
        x0 = 20 + k * 10
        fr[80:140, x0:x0 + 40] = 15
        fixed.append(fr)
    fixed = np.stack(fixed)
    assert wd._camera_motion_score(fixed) < 0.01

    # Moving / wrist camera: whole view pans across canvas while static white gripper stays at bottom
    wrist = []
    for k in range(12):
        x0 = k * 10
        y0 = k * 8
        fr = canvas[y0:y0 + 180, x0:x0 + 240].copy()
        fr[135:, 80:105] = 245
        fr[135:, 135:160] = 245
        wrist.append(fr)
    wrist = np.stack(wrist)
    assert wd._camera_motion_score(wrist) >= wd.MOVING_CAM_THR

    out = wd.compare_world(wrist, wrist)
    assert not out["flagged"]
    assert out["findings"][0]["kind"] == "SETUP DIFF"
    assert "wrist camera" in out["findings"][0]["detail"]
    assert float(out["heat_end"].max()) == 0.0

    # Slow wrist camera with huge high-contrast static white gripper jaws glued to the bottom 35%
    # (like so101_pill_sorting): top 65% + wide stride must still detect it as moving!
    slow_wrist = []
    for k in range(24):
        x0 = int(k * 3.5)
        y0 = int(k * 2.5)
        fr = canvas[y0:y0 + 180, x0:x0 + 240].copy()
        fr[120:, 20:95] = 250
        fr[120:, 145:220] = 250
        fr[120:, 95:145] = 15
        slow_wrist.append(fr)
    slow_wrist = np.stack(slow_wrist)
    mv_slow, sh_slow, kpt_slow = wd.moving_camera(slow_wrist)
    assert mv_slow, f"slow wrist cam with static bottom gripper missed: shift={sh_slow:.3f}, kept={kpt_slow:.2f}"
    assert not wd.moving_camera(fixed)[0]


def test_report_summary_recognizes_world_diff_kinds():
    """SAME OUTCOME is info-only (PASS / NO DIFF); MISSING OUTCOME / EXTRA CHANGE -> FAIL."""
    base_res = dict(fps=10, trim_a=(0, 10), trim_b=(0, 10), items=[], len_a=10, len_b=10)
    res_ok = dict(base_res, spatial_items=[dict(kind="SAME OUTCOME", a=[9, 9], b=[9, 9], step=9, end_step=9,
                                                peak_step=9, score=0.10, box=[0.5, 0.5, 0.6, 0.6], info=True,
                                                detail="same appeared change matched across A and B (shifted 10%)")])
    shown, verdict = summary(res_ok)
    assert verdict == "PASS"
    assert diff_badge(shown)[0] == "NO DIFF"

    res_fail = dict(base_res, spatial_items=[dict(kind="MISSING OUTCOME", a=[9, 9], b=[9, 9], step=9, end_step=9,
                                                  peak_step=9, score=1.0, box=[0.6, 0.2, 0.7, 0.4], info=False,
                                                  detail="world change in A did not happen in B")])
    shown_f, verdict_f = summary(res_fail)
    assert verdict_f == "FAIL"
    assert diff_badge(shown_f)[0] == "1 DIFF"


def test_several_good_runs_drop_noise_in_a_and_known_extras_in_b():
    """A one-off change in A (no other good run makes it) is not reported as MISSING; a B change that another good
    run also makes is not reported as EXTRA; the real outcome still is."""
    d = 32
    bg, obj, noise, mess = (np.eye(d, dtype=np.float32)[k] for k in range(4))
    goal = lambda: _fake_event("APPEARED", bg, obj, bg, cx=0.60, cy=0.35)
    a_noise = _fake_event("APPEARED", bg, noise, bg, cx=0.15, cy=0.15)
    wa = _wrap([goal(), a_noise])
    g1 = _wrap([goal(), _fake_event("APPEARED", bg, mess, bg, cx=0.80, cy=0.80)])
    g2 = _wrap([goal()])
    wb = _wrap([_fake_event("APPEARED", bg, mess, bg, cx=0.80, cy=0.80)])           # goal missing, mess like g1
    one = wd.match_with_refs([wa], wb)
    assert sum(f["kind"] == "MISSING OUTCOME" for f in one["findings"]) == 2       # 1 ref: noise counts as missing
    many = wd.match_with_refs([wa, g1, g2], wb)
    real = [f for f in many["findings"] if not f.get("info")]
    assert [f["kind"] for f in real] == ["MISSING OUTCOME"]                         # only the goal
    assert real[0]["box"] == goal()["box"] and many["dropped_a"] == 1


def test_robot_dropout_guard_keeps_retracted_end_frame_but_drops_true_dropout(monkeypatch):
    """When the robot cleanly retracts off-screen at the end (cov=0 and robot core pixels changed to empty table),
    keep that clean final frame! When GD drops out while the dark arm is still sitting there, drop the frame.
    (The experimental ROBOT_LEFT_CHECK, off by default; with it off, every low-coverage frame counts as a dropout.)"""
    from rollout_diff.world import plates
    monkeypatch.setattr(plates, "ROBOT_LEFT_CHECK", True)
    h, w = 64, 64
    bg = np.full((h, w, 3), 210, np.uint8)
    arm_mask = np.zeros((h, w), dtype=bool)
    arm_mask[10:40, 20:50] = True                                                   # ~22% coverage
    with_arm = bg.copy()
    with_arm[arm_mask] = 20                                                         # dark robot arm
    idx = np.array([0, 1, 2, 3])

    # Case 1: robot cleanly retracts off-screen at frame 3 (final frame shows empty table, not dark arm)
    frames_retract = np.stack([with_arm, with_arm, with_arm, bg])
    masks = np.stack([arm_mask, arm_mask, arm_mask, np.zeros((h, w), dtype=bool)])
    out_retract = wd._guard_robot_dropouts(masks, masks, frames_retract, idx)
    assert not out_retract[3].any()                                                 # clean retracted final frame KEPT!

    # Case 2: true GD dropout at frame 3 while dark arm is STILL sitting there -> frame 3 dropped (all True)
    frames_dropout = np.stack([with_arm, with_arm, with_arm, with_arm])
    out_drop = wd._guard_robot_dropouts(masks, masks, frames_dropout, idx)
    assert out_drop[3].all()                                                        # dropout frame safely blocked!

    # Case 3: interior single-frame dropout sandwiched between two robot frames -> safely blocked
    masks_mid = np.stack([arm_mask, np.zeros((h, w), dtype=bool), arm_mask, arm_mask])
    out_mid = wd._guard_robot_dropouts(masks_mid, masks_mid, frames_retract, idx)
    assert out_mid[1].all()


def test_fixed_cell_end_check_gate_and_detection():
    """Gated end-plate check fires ONLY on tight fixed-outcome cells (>=2 refs) and stays quiet on varied layouts."""
    G = wd.G
    rng = np.random.default_rng(42)
    table = rng.standard_normal(16).astype(np.float32); table /= np.linalg.norm(table)
    bg = np.broadcast_to(table, (G, G, 16)).copy()
    plate_up = rng.standard_normal(16).astype(np.float32); plate_up /= np.linalg.norm(plate_up)
    plate_flat = -plate_up                                                          # opposite appearance in rack

    def _mk(f0, f1):
        return dict(events=[], F0=f0.copy(), F1=f1.copy(),
                    score_map=np.zeros((G, G), np.float32), valid_cell=np.ones((G, G), bool))

    # Case 1: Fixed-outcome cell (3 refs end identically with upright plate at [12:16, 12:16])
    f1_ok = bg.copy()
    f1_ok[12:16, 12:16] = plate_up
    r0, r1, r2 = _mk(bg, f1_ok), _mk(bg, f1_ok), _mk(bg, f1_ok)
    # Candidate with harmless 1-cell shift -> NOT flagged (tolerated by rad=1)
    f1_shift = bg.copy()
    f1_shift[12:16, 13:17] = plate_up
    assert not wd.match_with_refs([r0, r1, r2], _mk(bg, f1_shift))["flagged"]
    # Candidate with stacked/flat plate in the rack -> FLAGGED with END DIFF on that exact patch!
    f1_bad = bg.copy()
    f1_bad[12:16, 12:16] = plate_flat
    res_bad = wd.match_with_refs([r0, r1, r2], _mk(bg, f1_bad))
    assert res_bad["flagged"] and res_bad["findings"][0]["kind"] == "END DIFF"
    bx = res_bad["findings"][0]["box"]
    assert bx[0] <= 13 / G and bx[2] >= 15 / G and bx[1] <= 13 / G and bx[3] >= 15 / G
    # 1-ref alone does NOT activate the multi-ref fixed-cell gate
    assert not wd.match_with_refs([r0], _mk(bg, f1_bad))["flagged"]

    # Case 2: Varied-outcome cell (good refs place objects in different spots -> ref_em_max > 0.32 -> gate CLOSED!)
    f1_v1, f1_v2 = bg.copy(), bg.copy()
    f1_v1[4:8, 4:8] = plate_up
    f1_v2[22:26, 22:26] = plate_up
    res_var = wd.match_with_refs([_mk(bg, f1_v1), _mk(bg, f1_v2), _mk(bg, f1_ok)], _mk(bg, f1_bad))
    assert not res_var["flagged"]


def test_plate_stitching_matches_local_exposure_without_seam():
    """Filling a robot-masked end hole from an earlier brighter frame must match surrounding exposure (no seam)."""
    from rollout_diff.world.plates import build_plates

    h, w = 80, 100
    # 10 frames: frames 0..7 are bright desk (195); frames 8..9 drop in exposure (170) with a masked arm on the right
    frames = np.full((10, h, w, 3), 195, np.uint8)
    frames[8:] = 170
    frames[8:, 20:50, 70:100] = 30  # dark arm entering right edge on last frames

    def fake_mask(fr, idx, run_motion):
        ms = np.zeros((len(idx), h, w), dtype=bool)
        for i, k in enumerate(idx):
            if k >= 8:
                ms[i, 20:50, 70:100] = True
        return ms

    fake_mask.dilate_frac = 0.04
    pl = build_plates(frames, use_robot_mask=True, mask_model=fake_mask)
    ep = pl["end_plate"]
    # Inside the stitched hole [25:45, 75:95] vs immediately outside [25:45, 50:65]: zero bright cutout seam!
    inside = float(ep[25:45, 75:95].mean())
    outside = float(ep[25:45, 50:65].mean())
    assert abs(inside - outside) < 3.0, f"expected seamless stitch, got inside={inside:.1f} vs outside={outside:.1f}"


def test_still_mask_ignores_smooth_shadow_but_flags_moving_object():
    """Smooth moving cast shadows stay marked still (no fake splice seams), while moving objects are flagged."""
    from rollout_diff.world.plates import _still_mask

    h, w = 160, 200
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Case 1: smooth drifting cast shadow (broad Gaussian darkening moving 20 px/frame, peak drop ~40, ΔRGB ~15/frame)
    shadow_frames = []
    for k in range(4):
        cx = 120.0 + 18.0 * k
        s = 40.0 * np.exp(-((xx - cx) ** 2 + (yy - 80.0) ** 2) / (2.0 * 35.0 ** 2))
        img = np.clip(190.0 - s, 0, 255).astype(np.uint8)
        shadow_frames.append(np.repeat(img[..., None], 3, axis=-1))
    st_shadow = _still_mask(np.stack(shadow_frames), np.array([1, 2, 3]))
    assert st_shadow.all(), f"smooth moving shadow punched non-still holes: still_frac={st_shadow.mean():.3f}"

    # Case 2: real crisp dark object/arm moving across the desk -> still=False along moving region
    obj_frames = []
    for k in range(4):
        img = np.full((h, w, 3), 190, np.uint8)
        x0 = 40 + 12 * k
        img[60:100, x0:x0 + 24] = 30
        obj_frames.append(img)
    st_obj = _still_mask(np.stack(obj_frames), np.array([1, 2]))
    assert not st_obj[0, 75:85, 52:76].all(), "real moving dark object was not flagged as moving"


def test_sharp_plates_traces_arm_attached_cable_and_inpaints_parked_arm():
    """_sharp_plates erases thin dangling cables attached to the arm, smoothly inpaints never-uncovered
    parked arm pixels, and keeps solid task objects sitting on the table untouched."""
    from rollout_diff.object_diff import _sharp_plates

    h, w = 160, 200
    frames = np.full((10, h, w, 3), 195, np.uint8)
    kf_idx = np.array([0, 2, 7, 8, 9], dtype=int)
    kf_raw = np.zeros((len(kf_idx), h, w), dtype=bool)

    # Permanent parked black robot base on right edge [40:80, 165:200] (never uncovered in end frames)
    frames[:, 40:80, 165:200] = 20
    kf_raw[:, 40:80, 165:200] = True

    # Solid 16x16 red task cube placed on table on final frames [110:126, 70:86]
    frames[7:, 110:126, 70:86] = (210, 35, 35)

    # On final frame (9), robot arm moves over top [20:42, 60:165] with a 2px black dangling cable below it
    frames[9, 20:42, 60:165] = 35
    kf_raw[4, 20:42, 60:165] = True
    frames[9, 42:65, 95:97] = 15   # 2px thin dangling cable physically plugged into the arm at y=42

    pl = _sharp_plates(frames, kf_masks=(kf_idx, kf_raw))
    ep = pl["end_plate"]
    # 1) Thin dangling cable at [48:62, 95:97] was traced & erased -> matches 195 wall!
    assert float(ep[48:62, 95:97].mean()) > 175.0, f"dangling arm cable leaked: mean={ep[48:62, 95:97].mean():.1f}"
    # 2) Parked black arm base [45:75, 170:195] was Telea-inpainted -> no raw black 20px robot silhouette!
    assert float(ep[45:75, 170:195].mean()) > 150.0, f"parked arm base not inpainted: mean={ep[45:75, 170:195].mean():.1f}"
    # 3) Solid red cube on table [112:124, 72:84] stayed 100% intact!
    cube_rgb = ep[112:124, 72:84].mean(axis=(0, 1))
    assert cube_rgb[0] > 180 and cube_rgb[1] < 60, f"solid task cube was damaged: rgb={cube_rgb}"
