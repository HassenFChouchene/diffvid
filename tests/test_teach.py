"""Teach / check on synthetic runs (no video, no model): regions, UNEXPECTED, INCOMPLETE, WRONG TARGET, quiet good run."""
import numpy as np

from diffvid import teach as T
from diffvid.world.config import G

D = 16
rng = np.random.default_rng(0)
unit = lambda v: (v / np.linalg.norm(v)).astype(np.float32)
TABLE, BOX1, BOX2 = unit(rng.normal(size=D)), unit(rng.normal(size=D)), unit(rng.normal(size=D))
APPLE, CORN = unit(rng.normal(size=D)), unit(rng.normal(size=D))
Z1, Z2 = (slice(4, 12), slice(2, 10)), (slice(4, 12), slice(22, 30))     # two boxes (rows, cols)


def scene():
    F = np.tile(TABLE, (G, G, 1)).astype(np.float32)
    F[Z1], F[Z2] = BOX1, BOX2
    return F


def run(items, placed):
    """items: [(kind_vec, (r, c))] start spots; placed: [(kind_vec, zone_slices or (r, c))] end spots."""
    S, E = scene(), scene()
    for v, (r, c) in items:
        S[r:r + 3, c:c + 3] = v
    for v, where in placed:
        if isinstance(where[0], slice):
            r, c = where[0].start + 2 + rng.integers(0, 3), where[1].start + 2 + rng.integers(0, 3)
        else:
            r, c = where
        E[r:r + 3, c:c + 3] = v
    change = 1.0 - (S * E).sum(-1)
    img = np.full((64, 64, 3), 180, np.uint8)
    ones = np.ones((G, G), bool)
    return dict(S=S, E=E, valid_s=ones, valid_e=ones, change=change.astype(np.float32), start_img=img, end_img=img)


def good():
    spots = [(int(rng.integers(18, 26)), int(rng.integers(10, 20))) for _ in range(2)]
    return run([(APPLE, spots[0]), (CORN, spots[1])], [(APPLE, Z1), (CORN, Z2)])


def test_teach_then_check_finds_each_kind_and_stays_quiet_on_good():
    model = T.teach([good() for _ in range(5)], log=None)
    assert len(model["meta"]["zones"]) == 2
    assert T.check(model, good()) == []

    left = run([(APPLE, (20, 12)), (CORN, (22, 16))], [(APPLE, Z1), (CORN, (22, 16))])   # corn never moved
    kinds = [c["kind"] for c in T.check(model, left)]
    assert "UNEXPECTED" in kinds and "INCOMPLETE" in kinds

    swapped = run([(APPLE, (20, 12)), (CORN, (22, 16))], [(CORN, Z1), (APPLE, Z2)])
    claims = T.check(model, swapped)
    assert sum(c["kind"] == "WRONG TARGET" for c in claims) == 2


def test_save_load_roundtrip(tmp_path):
    model = T.teach([good() for _ in range(3)], log=None)
    model["preview"] = np.zeros((32, 32, 3), np.uint8)
    p = tmp_path / "m.teach"
    T.save(model, p)
    m2 = T.load(p)
    assert p.exists() and m2["meta"]["n_runs"] == 3 and m2["zones"].shape == model["zones"].shape


def test_group_unusual_merges_moments_at_one_spot():
    it = lambda b0, b1, box, sc: dict(kind="UNUSUAL", a=[b0, b1], b=[b0, b1], step=b0, end_step=b1, peak_step=b0,
                                       score=sc, box=box, frames=b1 - b0 + 1)
    screw = [0.69, 0.88, 0.75, 0.94]
    items = [it(210, 212, screw, 1.0), it(215, 220, [0.63, 0.88, 0.69, 0.94], 1.8), it(400, 410, screw, 1.5),
             it(17, 45, [0.88, 0.25, 1.0, 0.38], 1.9)]
    g = T.group_unusual(items)
    assert len(g) == 2
    spot = next(x for x in g if x["moments"] == 3)
    assert spot["b"] == [210, 410] and spot["score"] == 1.8


def test_lasting_only_where_the_end_picture_changed():
    changed = np.zeros((G, G), bool)
    changed[20:23, 5:8] = True                                    # a thing dropped here stays
    assert T.lasting(changed, [5 / G, 20 / G, 8 / G, 23 / G])    # on it
    assert T.lasting(changed, [9 / G, 20 / G, 10 / G, 21 / G])   # within +-WIN cells
    assert not T.lasting(changed, [0.8, 0.1, 0.9, 0.2])           # a reflection far away: nothing lasting


def test_video_report_badge_matches_check_failure_verdict(tmp_path):
    """Passing check runs with UNUSUAL/info items must show PASS, not FAIL, in the video report."""
    model = T.teach([good() for _ in range(3)], log=None)
    fa = np.full((12, 64, 64, 3), 120, np.uint8)
    fb = fa.copy()
    path = [(i, i) for i in range(12)]
    res = dict(
        path=path, hunks=[], trim_a=(0, 12), trim_b=(0, 12), len_a=12, len_b=12, fps=10, fp="global",
        items=[dict(kind="MORE TIME", a=[2, 2], b=[2, 11], frames=12, slower=0, extra=12)],
        spatial_items=[dict(kind="UNUSUAL", a=[5, 6], b=[5, 6], step=5, end_step=6, peak_step=5,
                            score=1.5, box=[0.1, 0.1, 0.3, 0.3], frames=2, info=False)],
    )
    out_pass = tmp_path / "pass.html"
    T.write_video_report(model, "ref.mp4", "b.mp4", fa, fb, [], out_pass, fps=10, res=dict(res))
    assert '<span class="verdict pass">PASS</span>' in out_pass.read_text(encoding="utf-8")

    out_fail = tmp_path / "fail.html"
    fail_claim = dict(kind="UNEXPECTED", box=[0.1, 0.1, 0.3, 0.3], text="unexpected", evidence="test")
    T.write_video_report(model, "ref.mp4", "b.mp4", fa, fb, [fail_claim], out_fail, fps=10, res=dict(res))
    assert '<span class="verdict fail">FAIL</span>' in out_fail.read_text(encoding="utf-8")


def test_wrong_layout_is_not_drawn_as_box(tmp_path):
    """WRONG LAYOUT stays a failure claim in the list, without drawing a giant full-region box over images/videos."""
    model = T.teach([good() for _ in range(3)], log=None)
    img = np.full((64, 64, 3), 120, np.uint8)
    zl = dict(kind="WRONG LAYOUT", box=[0.2, 0.2, 0.8, 0.8], text="region 1 layout", evidence="0.20 vs 0.15")
    assert np.array_equal(T.draw(img, [zl]), T.draw(img, []))

    fa = np.full((12, 64, 64, 3), 120, np.uint8)
    fb = fa.copy()
    res = dict(path=[(i, i) for i in range(12)], hunks=[], trim_a=(0, 12), trim_b=(0, 12),
               len_a=12, len_b=12, fps=10, fp="global", items=[], spatial_items=[])
    out = tmp_path / "zl.html"
    T.write_video_report(model, "ref.mp4", "b.mp4", fa, fb, [zl], out, fps=10, res=res)
    txt = out.read_text(encoding="utf-8")
    assert '<span class="verdict fail">FAIL</span>' in txt
    assert '"kind": "WRONG LAYOUT"' in txt and '"box": null' in txt


def test_self_bg_handles_dark_lighting_without_erasing_objects():
    """Cross-session lighting drop on a bare mat should pass, while a leftover bright/colored object still fails."""
    rng2 = np.random.default_rng(7)
    u = lambda: unit(rng2.normal(size=D))
    MAT_BRIGHT, MAT_DARK, TOWEL, RED_OBJ = u(), u(), u(), u()

    def make_fold(mat_rgb, mat_vec, cleared=True, red_spot=False):
        S = np.tile(mat_vec, (G, G, 1)).astype(np.float32)
        E = np.tile(mat_vec, (G, G, 1)).astype(np.float32)
        # Towel occupies top-right [4:14, 16:28] at start; in good runs it clears to bare mat at end
        S[4:14, 16:28] = TOWEL
        if not cleared:
            E[4:14, 16:28] = TOWEL
        # Add subtle static border so image has contrast > 5
        img_s = np.full((64, 64, 3), mat_rgb, np.uint8)
        img_s[:, :8] = (20, 20, 20)
        img_e = img_s.copy()
        img_s[8:28, 32:56] = (240, 240, 240)
        if not cleared:
            img_e[8:28, 32:56] = (240, 240, 240)
        if red_spot:
            E[18:24, 10:16] = RED_OBJ
            S[18:24, 10:16] = RED_OBJ
            img_e[36:48, 20:32] = (220, 40, 40)
            img_s[36:48, 20:32] = (220, 40, 40)
        change = (1.0 - (S * E).sum(-1)).astype(np.float32)
        ones = np.ones((G, G), bool)
        reach = np.zeros((G, G), bool)
        reach[:, 9:] = True  # workspace covers the desk mat, excluding the sharp static border at x=4 (+-WIN)
        return dict(S=S, E=E, valid_s=ones, valid_e=ones, change=change, reach=reach, start_img=img_s, end_img=img_e)

    # Teach on 4 bright-room demos (mat RGB ~185)
    model = T.teach([make_fold((185, 185, 185), MAT_BRIGHT, cleared=True) for _ in range(4)], log=None)
    assert "self_bg_anc" in model

    # 1) Dark-room clean fold (mat RGB ~90, shifted DINOv2 vector MAT_DARK) -> self-bg recognises bare mat -> OK!
    dark_good = make_fold((90, 90, 90), MAT_DARK, cleared=True)
    assert T.check(model, dark_good) == []

    # 2) Dark-room failed fold (white towel still unfolded at top-right) -> STILL FAILS!
    dark_fail = make_fold((90, 90, 90), MAT_DARK, cleared=False)
    assert len(T.check(model, dark_fail)) > 0

    # 3) Dark-room run with a forgotten red object on the bare mat -> STILL CAUGHT!
    dark_red = make_fold((90, 90, 90), MAT_DARK, cleared=True, red_spot=True)
    assert any(c["kind"] == "UNEXPECTED" for c in T.check(model, dark_red))


def test_already_done_region_demotes_to_amber_difference(tmp_path):
    """A run that started already in the goal state (and ends matching good runs) gets amber ALREADY DONE, not FAIL."""
    rng3 = np.random.default_rng(11)
    u = lambda: unit(rng3.normal(size=D))
    MAT, TOWEL = u(), u()
    ones = np.ones((G, G), bool)
    img = np.full((64, 64, 3), 180, np.uint8)

    def mk(start_folded=False, end_folded=True):
        S = np.tile(MAT, (G, G, 1)).astype(np.float32)
        E = np.tile(MAT, (G, G, 1)).astype(np.float32)
        if not start_folded:
            S[4:14, 16:28] = TOWEL
        if not end_folded:
            E[4:14, 16:28] = TOWEL
        # Add mild jitter to end in good runs so var_e > var_s forms a zone on [4:14, 16:28]
        if end_folded:
            E[4:14, 16:28] = unit(MAT + 0.05 * rng3.normal(size=D))
        ch = (1.0 - (S * E).sum(-1)).astype(np.float32)
        return dict(S=S, E=E, valid_s=ones, valid_e=ones, change=ch, start_img=img, end_img=img)

    model = T.teach([mk(False, True) for _ in range(4)], log=None)
    assert len(model["meta"]["zones"]) == 1

    # Already folded at start AND folded at end -> ALREADY DONE (difference), NOT INCOMPLETE (failure)
    cl_done = T.check(model, mk(True, True))
    assert [c["kind"] for c in cl_done] == ["ALREADY DONE"]
    assert cl_done[0]["type"] == "difference" and cl_done[0]["box"] is None

    # Video report for ALREADY DONE must show PASS, not FAIL
    fa = np.full((12, 64, 64, 3), 120, np.uint8)
    res = dict(path=[(i, i) for i in range(12)], hunks=[], trim_a=(0, 12), trim_b=(0, 12),
               len_a=12, len_b=12, fps=10, fp="global", items=[], spatial_items=[])
    out = tmp_path / "already_done.html"
    T.write_video_report(model, "ref.mp4", "b.mp4", fa, fa.copy(), cl_done, out, fps=10, res=res)
    txt = out.read_text(encoding="utf-8")
    assert '<span class="verdict pass">PASS</span>' in txt and '"kind": "ALREADY DONE"' in txt

    # Unfolded at start AND still unfolded at end -> STILL red INCOMPLETE (failure)!
    cl_fail = T.check(model, mk(False, False))
    assert any(c["kind"] == "INCOMPLETE" for c in cl_fail)


def test_occluded_region_does_not_false_trigger_incomplete():
    """When the robot arm masks most of a region at the end frame, INCOMPLETE must not fire."""
    model = T.teach([good() for _ in range(5)], log=None)
    st = good()
    # Mask out Z1 at the end (simulating arm parked over plate/bin at final frame)
    st["valid_e"] = st["valid_e"].copy()
    st["valid_e"][Z1] = False
    cl = T.check(model, st)
    assert not any(c["kind"] == "INCOMPLETE" for c in cl)


def test_two_scale_wrong_layout_tolerates_pile_order_but_catches_wrong_item():
    """Mild 4x4 pile reshuffle of the SAME items in a bin passes (content k=1 unchanged),
    while a wrong item inside the bin shifts k=1 content and fails WRONG LAYOUT."""
    rng4 = np.random.default_rng(42)
    u = lambda: unit(rng4.normal(size=D))
    BIN, V1, V2, WRONG = u(), u(), u(), u()
    ones = np.ones((G, G), bool)
    img = np.full((64, 64, 3), 180, np.uint8)

    def make_bin(spots):
        S = np.tile(TABLE, (G, G, 1)).astype(np.float32)
        E = np.tile(TABLE, (G, G, 1)).astype(np.float32)
        S[4:16, 4:16] = BIN
        E[4:16, 4:16] = BIN
        for vec, r, c in spots:
            E[r:r + 3, c:c + 3] = unit(vec + 0.03 * rng4.normal(size=D))
        ch = (1.0 - (S * E).sum(-1)).astype(np.float32)
        return dict(S=S, E=E, valid_s=ones, valid_e=ones, change=ch, start_img=img, end_img=img)

    # 4 teach runs with V1 and V2 in slightly varying bin positions (pile jitter)
    teach_runs = [
        make_bin([(V1, 5, 5), (V2, 10, 10)]),
        make_bin([(V1, 5, 6), (V2, 10, 9)]),
        make_bin([(V1, 6, 5), (V2, 9, 10)]),
        make_bin([(V1, 6, 6), (V2, 9, 9)]),
    ]
    model = T.teach(teach_runs, log=None)
    assert "zone_contents" in model

    # 1) Same items V1 and V2 shifted slightly inside the bin -> k=1 content identical -> NO WRONG LAYOUT!
    rearranged = make_bin([(V1, 5, 7), (V2, 11, 10)])
    cl_same = T.check(model, rearranged)
    assert not any(c["kind"] == "WRONG LAYOUT" for c in cl_same)

    # 2) Wrong item replaces V2 in the bin -> k=1 content jumps -> WRONG LAYOUT fires!
    wrong_item = make_bin([(V1, 5, 5), (WRONG, 10, 10)])
    cl_bad = T.check(model, wrong_item)
    assert any(c["kind"] == "WRONG LAYOUT" for c in cl_bad)


def test_local_flat_shadow_does_not_trigger_unexpected():
    """A localized soft-shadow brightness shift on a blank flat tabletop should pass, while a real object still fails."""
    rng5 = np.random.default_rng(19)
    u = lambda: unit(rng5.normal(size=D))
    DESK, SHADOW_VEC, BLUE_OBJ, ITEM = u(), u(), u(), u()
    ones = np.ones((G, G), bool)

    def mk(local_shadow=False, blue_obj=False):
        S = np.tile(DESK, (G, G, 1)).astype(np.float32)
        E = np.tile(DESK, (G, G, 1)).astype(np.float32)
        # Task item starts mid-left and lands in bottom bin [22:28, 8:16]
        S[12:15, 10:13] = ITEM
        E[23:26, 10:13] = ITEM
        img_s = np.full((64, 64, 3), (175, 178, 182), np.uint8)
        img_s[44:58, 16:34] = (25, 25, 25)       # dark bin (gives global contrast > 5)
        img_e = img_s.copy()
        if local_shadow:
            # Pure smooth brightness shift (+15 RGB, same chroma, zero edges) on far-right bare desk
            E[8:14, 26:32] = SHADOW_VEC
            img_e[16:28, 52:64] = (190, 193, 197)
        if blue_obj:
            # Real colored object in the exact same far-right spot
            E[8:14, 26:32] = BLUE_OBJ
            img_e[18:26, 54:62] = (35, 90, 210)
        ch = (1.0 - (S * E).sum(-1)).astype(np.float32)
        return dict(S=S, E=E, valid_s=ones, valid_e=ones, change=ch, reach=ones, start_img=img_s, end_img=img_e)

    model = T.teach([mk() for _ in range(5)], log=None)
    # 1) Localized soft shadow on blank desk -> suppressed cleanly (PASS)
    assert T.check(model, mk(local_shadow=True)) == []
    # 2) Real colored object at the exact same spot -> STILL triggers UNEXPECTED (FAIL)
    assert any(c["kind"] == "UNEXPECTED" for c in T.check(model, mk(blue_obj=True)))


def test_unexpected_skips_arm_occluded_bank_cells():
    """Cells permanently occluded by a parked robot arm in the teach bank (Ve_bank < 50% valid)
    must never fire UNEXPECTED when uncovered in a check run."""
    rng6 = np.random.default_rng(23)
    u = lambda: unit(rng6.normal(size=D))
    DESK, ITEM, ARM_PATCH = u(), u(), u()
    img = np.full((64, 64, 3), 185, np.uint8)

    def mk(arm_occluded=True, show_arm_patch=False):
        S = np.tile(DESK, (G, G, 1)).astype(np.float32)
        E = np.tile(DESK, (G, G, 1)).astype(np.float32)
        S[10:14, 10:14] = ITEM
        E[22:26, 10:14] = ITEM
        ve = np.ones((G, G), bool)
        if arm_occluded:
            ve[8:14, 22:28] = False  # robot arm parks here in all teach demos
        if show_arm_patch:
            E[8:14, 22:28] = ARM_PATCH
        ch = (1.0 - (S * E).sum(-1)).astype(np.float32)
        return dict(S=S, E=E, valid_s=np.ones((G, G), bool), valid_e=ve,
                    change=ch, reach=np.ones((G, G), bool), start_img=img, end_img=img)

    model = T.teach([mk(arm_occluded=True) for _ in range(5)], log=None)
    # Check run uncovers that parked-arm spot -> must NOT fire UNEXPECTED
    cl = T.check(model, mk(arm_occluded=False, show_arm_patch=True))
    assert not any(c["kind"] == "UNEXPECTED" for c in cl)


def test_wrong_target_never_fires_on_negative_margin_and_layout_floor_tolerates_tight_jitter():
    """WRONG TARGET requires positive look-alike margin (sim_other > sim_own), and near-identical
    rigid placements (layout < LAYOUT_FLOOR, content < CONTENT_FLOOR) must not fire WRONG LAYOUT."""
    rng7 = np.random.default_rng(31)
    u = lambda: unit(rng7.normal(size=D))
    DESK, OBJ_A, OBJ_B, NOISE = u(), u(), u(), u()
    ones = np.ones((G, G), bool)
    img = np.full((64, 64, 3), 180, np.uint8)

    def mk(va, vb, jitter=0.0):
        S = np.tile(DESK, (G, G, 1)).astype(np.float32)
        E = np.tile(DESK, (G, G, 1)).astype(np.float32)
        E[4:10, 4:10] = unit(va + jitter * rng7.normal(size=D)) if jitter else va
        E[4:10, 20:26] = unit(vb + jitter * rng7.normal(size=D)) if jitter else vb
        ch = (1.0 - (S * E).sum(-1)).astype(np.float32)
        return dict(S=S, E=E, valid_s=ones, valid_e=ones, change=ch, start_img=img, end_img=img)

    model = T.teach([mk(OBJ_A, OBJ_B, jitter=0.02) for _ in range(5)], log=None)
    assert model["meta"]["wrong_thr"] is not None and model["meta"]["wrong_thr"] >= T.WRONG_MARGIN

    # Mild perturbation of OBJ_A (~0.10 cosine away from OBJ_A, still orthogonal to OBJ_B -> negative margin!)
    slightly_noisy_a = unit(OBJ_A + 0.14 * NOISE)
    cl_ok = T.check(model, mk(slightly_noisy_a, OBJ_B))
    assert not any(c["kind"] == "WRONG TARGET" for c in cl_ok)
    assert not any(c["kind"] == "WRONG LAYOUT" for c in cl_ok)

    # Actual swap (OBJ_B placed in region 1, OBJ_A in region 2 -> positive margin!) -> WRONG TARGET fires!
    cl_swap = T.check(model, mk(OBJ_B, OBJ_A))
    assert any(c["kind"] == "WRONG TARGET" for c in cl_swap)


def test_video_report_waits_for_settled_box_and_maps_progressive_track_steps(tmp_path):
    """Outcome boxes must never appear before the object arrives/settles in the box, and SAM 2.1
    trajectories must emit per-point `track_steps` so the yellow line grows strictly behind the object."""
    import json, re

    n, h, w = 40, 64, 80
    fa = np.full((n, h, w, 3), 185, np.uint8)
    fb = np.full((n, h, w, 3), 185, np.uint8)
    # Red cube starts at top-left (frames 0..11), slides across frames 12..27, settles at bottom-right (28..39)
    for k in range(n):
        if k < 12:
            cx, cy = 14, 14
        elif k < 28:
            t = (k - 12) / 16.0
            cx, cy = int(round(14 + 46 * t)), int(round(14 + 34 * t))
        else:
            cx, cy = 60, 48
        fb[k, cy - 6:cy + 6, cx - 6:cx + 6] = (210, 30, 30)

    res = dict(fps=10, trim_a=(0, n), trim_b=(0, n), len_a=n, len_b=n, fp="global",
               path=[(k, k) for k in range(n)], items=[])
    claims = [
        dict(kind="NOT PLACED", box=[0.65, 0.62, 0.85, 0.88], score=0.4, from_b=10,
             text="the red thing from top-left ends bottom-right", evidence="0.40 away",
             track=[[0.18, 0.22], [0.40, 0.42], [0.60, 0.60], [0.75, 0.75]],
             track_f=[12, 18, 23, 28]),
        dict(kind="STILL HELD", box=[0.65, 0.62, 0.85, 0.88], score=0.5, from_b=5,
             text="still held at end", evidence="no good run ends holding it"),
    ]
    out = tmp_path / "rep.html"
    T.write_video_report(dict(meta=dict(n_runs=5)), "good.mp4", "bad.mp4", fa, fb, claims, out, fps=10, res=res)
    D = json.loads(re.search(r"const D = (\{.*?\});\n", out.read_text(encoding="utf-8"), re.S).group(1))
    by_k = {it["kind"]: it for it in D["items"]}
    # NOT PLACED box must wait until the cube actually lands & settles (~frame 27-28), NOT frame 10!
    assert by_k["NOT PLACED"]["steps"][0] >= 26, f"box drew too early: {by_k['NOT PLACED']['steps']}"
    assert by_k["NOT PLACED"]["track_steps"] == [12, 18, 23, 28]
    # STILL HELD only shows in the final 2 seconds (frames >= 19), NOT at frame 5!
    assert by_k["STILL HELD"]["steps"][0] >= 19, f"STILL HELD drew too early: {by_k['STILL HELD']['steps']}"


def test_zero_region_teach_message_and_html_hint(tmp_path):
    """Tasks with 0 fixed end-state regions log a reassuring message and show --objects hint in HTML."""
    logs = []
    # Return-to-start runs: end equals start, so 0 fixed changed regions
    idle = lambda: run([], [])
    model = T.teach([idle() for _ in range(3)], log=logs.append)
    assert model["meta"]["zones"] == []
    assert any("0 fixed end-state region(s)" in m and "normal" in m and "--objects" in m for m in logs)

    out = tmp_path / "check.html"
    note = dict(kind="UNUSUAL", text="unusual at B 2.0 s", box=[0.2, 0.2, 0.4, 0.4], type="info", evidence="no lasting change")
    T.write_report(model, [dict(name="ep0", claims=[], notes=[note], end_img=idle()["end_img"], href="ep0.html")], out)
    html = out.read_text(encoding="utf-8")
    assert "no fixed end-state region" in html
    assert "1 mid-run moment(s) noted" in html and "--objects" in html
    assert "PASS" in html and "no zone found" not in html


def test_draw_clamps_right_edge_region_label():
    """Region label near x=1.0 stays inside the image width instead of clipping off the right border."""
    img = np.zeros((100, 120, 3), np.uint8)
    drawn = T.draw(img, [], zones=[dict(id=1, box=[0.90, 0.40, 1.0, 0.70])])
    # Clamped label starts to the left of x=0.90*120=108 so pixels exist in [50..107] on label rows
    assert drawn[40:60, 50:107].sum() > 0


def test_cpu_only_warning_and_packaging_and_cli_help(monkeypatch, capsys):
    """select_device warns once for CPU-only PyTorch, pyproject declares torchvision, and --help lists subcommands."""
    import re
    from pathlib import Path
    import torch
    from diffvid.world import models

    root = Path(__file__).resolve().parent.parent
    world_line = re.search(r"^world = \[(.*?)\]", (root / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    world_deps = [d.strip().strip("'\"").lower() for d in world_line.split(",")]   # no tomllib: CI also runs Python 3.10
    assert any(d.startswith("torchvision") for d in world_deps)

    # CPU-only PyTorch warning emits Windows cu128 fix once
    monkeypatch.setattr(models, "_WARNED_CPU", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)
    msgs = []
    assert models.select_device(log=msgs.append) == "cpu"
    assert models.select_device(log=msgs.append) == "cpu"
    assert len(msgs) == 1 and "CPU-only" in msgs[0] and "download.pytorch.org/whl/cu128" in msgs[0]

    # Top-level --help advertises teach/check/batch/calibrate
    from diffvid import cli
    import pytest
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    help_txt = capsys.readouterr().out
    for cmd in ("diffvid teach", "diffvid check", "diffvid batch", "diffvid calibrate"):
        assert cmd in help_txt


def test_v11_consensus_workspace_ignores_saturated_reach_and_offtable_glare():
    """v1.1: a single noisy demo with a saturated whole-frame reach blob must not blow up workspace to 100%,
    and off-workspace background changes must not trigger UNEXPECTED false FAILs."""
    # 4 good runs where task happens in the middle-left; run #0 has a saturated reach blob (95% of frame)
    goods = []
    for k in range(4):
        r = run([(APPLE, (12, 12))], [(APPLE, (20, 12))])
        reach = np.zeros((G, G), bool)
        if k == 0:
            reach[:, :] = True                          # saturated whole-frame motion misfire
        else:
            reach[10:28, 10:22] = True                  # true robot reach envelope
        r["reach"] = reach
        goods.append(r)
    model = T.teach(goods, log=None)
    ws = model["workspace"].astype(bool)
    assert float(ws.mean()) < 0.65, f"workspace blew up to {ws.mean():.2f}"

    # Eval run succeeds on task, but has an off-workspace background wall change in the top-right corner (0..5, 26..32)
    ev = run([(APPLE, (12, 12))], [(APPLE, (20, 12)), (CORN, (1, 27))])
    ev["reach"] = goods[1]["reach"].copy()
    claims = T.check(model, ev)
    assert not any(c["kind"] == "UNEXPECTED" for c in claims), f"off-workspace glare caused false UNEXPECTED: {claims}"


def test_v11b_task_object_gate_ignores_static_lamp_but_catches_leftover_and_dropped():
    """v1.1b: an unchanged non-flat background fixture (turned-off room lamp) inside workspace is ignored,
    while both a leftover task object (unchanged) and a newly dropped foreign object (changed) still FAIL."""
    rng6 = np.random.default_rng(23)
    u = lambda: unit(rng6.normal(size=D))
    DESK, LAMP_ON, LAMP_OFF, LEGO, DROPPED = u(), u(), u(), u(), u()
    ones = np.ones((G, G), bool)

    def mk(start_rc=(16, 10), lamp_off=False, leftover=False, dropped=False):
        S = np.tile(DESK, (G, G, 1)).astype(np.float32)
        E = np.tile(DESK, (G, G, 1)).astype(np.float32)
        # Non-flat background lamp fixture in top-right [2:8, 22:28] (inside workspace reach)
        S[2:8, 22:28] = LAMP_OFF if lamp_off else LAMP_ON
        E[2:8, 22:28] = LAMP_OFF if lamp_off else LAMP_ON
        # Task object: orange LEGO picked up from varying table spots and placed in bin [24:28, 4:8]
        sr, sc = start_rc
        S[sr:sr + 4, sc:sc + 4] = LEGO
        if leftover:
            E[sr:sr + 4, sc:sc + 4] = LEGO
        else:
            E[24:28, 4:8] = LEGO
        if dropped:
            E[12:16, 18:22] = DROPPED
        # High-contrast textured lamp corner (not flat), flat grey desk elsewhere
        img_s = np.full((64, 64, 3), (180, 180, 180), np.uint8)
        img_s[4:16:2, 44:56] = (250, 250, 250)
        img_s[5:16:2, 44:56] = (20, 20, 20)
        img_s[sr * 2:(sr + 4) * 2, sc * 2:(sc + 4) * 2] = (230, 110, 20)   # orange Lego at start
        img_e = np.full((64, 64, 3), (180, 180, 180), np.uint8)
        img_e[4:16:2, 44:56] = (250, 250, 250)
        img_e[5:16:2, 44:56] = (20, 20, 20)
        if leftover:
            img_e[sr * 2:(sr + 4) * 2, sc * 2:(sc + 4) * 2] = (230, 110, 20)
        else:
            img_e[48:56, 8:16] = (230, 110, 20)
        if dropped:
            img_e[24:32, 36:44] = (30, 90, 220)
        if lamp_off:
            img_s[4:16, 44:56] = (40, 40, 40)
            img_e[4:16, 44:56] = (40, 40, 40)
        ch = (1.0 - (S * E).sum(-1)).astype(np.float32)
        return dict(S=S, E=E, valid_s=ones, valid_e=ones, change=ch, reach=ones, start_img=img_s, end_img=img_e)

    model = T.teach([mk(rc) for rc in ((14, 10), (16, 14), (12, 16), (18, 12))], log=None)
    assert "task_obj_bank" in model and len(model["task_obj_bank"]) > 0

    # 1) Lamp turned off at start+end, all Legos cleared -> PASS (0 UNEXPECTED)
    cl_lamp = T.check(model, mk((14, 12), lamp_off=True))
    assert not any(c["kind"] == "UNEXPECTED" for c in cl_lamp), f"turned-off lamp falsely flagged: {cl_lamp}"

    # 2) Lamp turned off AND leftover Lego never picked up -> FAIL (UNEXPECTED on Lego)
    cl_left = T.check(model, mk((14, 12), lamp_off=True, leftover=True))
    assert any(c["kind"] == "UNEXPECTED" for c in cl_left), f"leftover Lego missed: {cl_left}"

    # 3) Lamp turned off AND foreign object dropped during run -> FAIL (UNEXPECTED on dropped item)
    cl_drop = T.check(model, mk((14, 12), lamp_off=True, dropped=True))
    assert any(c["kind"] == "UNEXPECTED" for c in cl_drop), f"dropped foreign object missed: {cl_drop}"


def test_main_object_bank_strips_table_and_ignores_distractors():
    """0-region teach keeps only foreground picked/placed main-object patches (no bare table),
    so --ignore-distractors skips a shadowed/nudged tabletop distractor while still catching the main object."""
    rng7 = np.random.default_rng(31)
    u = lambda: unit(rng7.normal(size=D))
    TABLE, MAIN_OBJ, AIRPOD, AIRPOD_SHADOW = u(), u(), u(), unit(0.85 * u() + 0.15 * u())
    ones = np.ones((G, G), bool)

    def mk_zero_zone(src_rc, dst_rc, distractor=False, nudge_distractor=False, leave_main=False):
        S = np.tile(TABLE, (G, G, 1)).astype(np.float32)
        E = np.tile(TABLE, (G, G, 1)).astype(np.float32)
        sr, sc = src_rc
        dr, dc = dst_rc
        S[sr:sr + 3, sc:sc + 3] = MAIN_OBJ
        if leave_main:
            E[sr:sr + 3, sc:sc + 3] = MAIN_OBJ
        else:
            E[dr:dr + 3, dc:dc + 3] = MAIN_OBJ
        if distractor:
            S[6:10, 6:10] = AIRPOD
            E[6:10, 6:10] = AIRPOD_SHADOW if nudge_distractor else AIRPOD
        img = np.full((64, 64, 3), (220, 220, 220), np.uint8)
        ch = (1.0 - (S * E).sum(-1)).astype(np.float32)
        return dict(S=S, E=E, valid_s=ones, valid_e=ones, change=ch, reach=ones, start_img=img, end_img=img)

    # 4 demos with 4 disjoint landing spots -> 0 fixed end-state regions
    demos = [
        mk_zero_zone((14, 10), (20, 20)),
        mk_zero_zone((14, 14), (24, 24)),
        mk_zero_zone((18, 10), (20, 26)),
        mk_zero_zone((18, 14), (26, 20)),
    ]
    model = T.teach(demos, log=None)
    tb = model["task_obj_bank"].astype(np.float32)
    assert len(tb) > 0
    # Verify bare table was stripped out of the main-object bank
    assert float((tb @ TABLE).max()) < 0.78
    assert float((tb @ MAIN_OBJ).max()) > 0.95

    # 1) Main object placed + shadowed/nudged distractor at start -> PASS with --ignore-distractors
    ev_dist = mk_zero_zone((14, 10), (20, 20), distractor=True, nudge_distractor=True, leave_main=False)
    assert not any(c["kind"] == "UNEXPECTED" for c in T.check(model, ev_dist, ignore_distractors=True))

    # 2) Main object left unpicked on table + distractor -> STILL FAILS on main object
    ev_fail = mk_zero_zone((14, 10), (20, 20), distractor=True, leave_main=True)
    assert any(c["kind"] == "UNEXPECTED" for c in T.check(model, ev_fail, ignore_distractors=True))


def test_auto_ecc_camera_drift_alignment():
    """Auto ECC detects aligned scenes (OK), auto-corrects mild tripod bumps (CORRECTED),
    and emits CAMERA MOVED for severe bumps (>6 deg)."""
    import cv2

    rng = np.random.default_rng(7)
    h, w = 240, 320
    ref = np.full((h, w, 3), 140, np.uint8)
    for _ in range(45):
        x0, y0 = int(rng.integers(10, w - 50)), int(rng.integers(10, h - 50))
        bw, bh = int(rng.integers(14, 42)), int(rng.integers(14, 42))
        col = tuple(int(c) for c in rng.integers(30, 230, size=3))
        cv2.rectangle(ref, (x0, y0), (x0 + bw, y0 + bh), col, -1)
    ref = cv2.GaussianBlur(ref, (3, 3), 0.8)

    def _warp(im, dx, dy, deg):
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
        M[0, 2] += dx
        M[1, 2] += dy
        return cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 1) Unmoved camera -> OK (no unnecessary warp)
    d_ok = T.estimate_camera_drift(ref, ref.copy())
    assert d_ok["status"] == "OK" and d_ok["M"] is None

    # 2) Mild bump (+10px, -6px, +2.5 deg) -> CORRECTED with high ECC correlation
    bumped = _warp(ref, 10.0, -6.0, 2.5)
    d_fix = T.estimate_camera_drift(ref, bumped)
    assert d_fix["status"] == "CORRECTED" and d_fix["M"] is not None
    assert d_fix["cc1"] > 0.95 and abs(d_fix["deg"] - 2.5) < 0.6

    # 3) Severe bump (+12 deg) -> CAMERA_MOVED diagnostic claim
    severe = _warp(ref, 20.0, 15.0, 12.0)
    d_bad = T.estimate_camera_drift(ref, severe)
    assert d_bad["status"] == "CAMERA_MOVED"
    m_dummy = T.teach([run([(APPLE, (12, 12))], [(APPLE, (20, 12))]) for _ in range(3)], log=None)
    s_bad = run([(APPLE, (12, 12))], [(APPLE, (20, 12))])
    s_bad["drift"] = d_bad
    claims = T.check(m_dummy, s_bad)
    assert len(claims) == 1 and claims[0]["kind"] == "CAMERA MOVED"


def test_auto_region_zoom_boxes_and_gating():
    """_zoom_boxes_from_mask produces tight <=0.55 or split <=0.72 crop boxes for localized or wide tasks."""
    ch = np.zeros((2, G, G), bool)
    ch[:, 10:18, 10:18] = True
    z = np.zeros((1, G, G), bool)
    z[0, 10:18, 10:18] = True
    ws = np.ones((G, G), bool)
    boxes = T._zoom_boxes_from_mask(ch, z, ws)
    assert len(boxes) == 1
    b = boxes[0]
    assert (b[2] - b[0]) * (b[3] - b[1]) <= 0.55

    # Wide 2-cluster task (left pick + right place) splits into 2 tight crops
    ch2 = np.zeros((2, G, G), bool)
    ch2[:, 4:10, 2:8] = True
    ch2[:, 18:26, 22:30] = True
    boxes2 = T._zoom_boxes_from_mask(ch2, np.zeros((0, G, G), bool), ws)
    assert len(boxes2) == 2
    for b in boxes2:
        assert (b[2] - b[0]) * (b[3] - b[1]) <= T.ZOOM_MAX_AREA


def test_start_as_end_zoom_auto_calibration(monkeypatch):
    """Start-as-End pseudo-failure calibration stays at 5 cells on big objects and tightens to 2 cells on tiny objects."""
    rng_z = np.random.default_rng(42)
    BG = unit(rng_z.normal(size=D))
    OBJ = rng_z.normal(size=D)
    OBJ = unit(OBJ - float(np.dot(OBJ, BG)) * BG)  # orthogonal -> cosine distance = 1.0
    img_e = np.random.default_rng(1).integers(20, 200, (64, 64, 3), dtype=np.uint8)
    img_s = img_e.copy()
    img_s[0, 0, 0] = 255  # tag start vs end for mock extractor
    ones = np.ones((G, G), bool)

    def _run_case(obj_size):
        def _fake_zoom(img_rgb, valid_g, zboxes):
            F = np.tile(BG, (G, G, 1)).astype(np.float32)
            if int(img_rgb[0, 0, 0]) == 255:  # start image has unpicked object of size obj_size
                F[12:12 + obj_size, 12:12 + 1] = OBJ
            return [F for _ in zboxes], [ones.copy() for _ in zboxes]

        monkeypatch.setattr(T, "_zoom_crops_feats", _fake_zoom)
        ch = np.zeros((3, G, G), bool)
        ch[:, 10:18, 10:18] = True
        states = [dict(start_img=img_s, end_img=img_e, valid_s=ones, valid_e=ones) for _ in range(3)]
        return T._learn_region_zoom(states, ch, np.zeros((0, G, G), bool), ones)

    # Big object (6 zoomed cells) -> stays conservative at zoom_min_cells == 5
    big = _run_case(6)
    assert int(big["zoom_min_cells"][0]) == 5

    # Tiny object (2 zoomed cells) -> auto-tightens to zoom_min_cells == 2
    tiny = _run_case(2)
    assert int(tiny["zoom_min_cells"][0]) == 2


def test_stuck_arm_end_guard(tmp_path):
    """Stuck-arm guard flags an extended arm when good demos retract consistently, persists via save/load, and self-disables when demo end poses vary."""
    # 1) Consistent home pose (top-left [0:8, 0:8]) -> extended arm in center triggers INCOMPLETE
    home = np.zeros((64, 64), bool)
    home[0:16, 0:16] = True
    good_demos = []
    for _ in range(3):
        s = run([(APPLE, (12, 12))], [(APPLE, (20, 12))])
        s["arm_end"] = home.copy()
        good_demos.append(s)
    m = T.teach(good_demos, log=None)
    p = tmp_path / "arm.teach"
    T.save(m, p)
    m = T.load(p)
    assert "arm_end_union" in m and "arm_end_bar" in m

    # Retracted good run -> PASS
    s_ok = run([(APPLE, (12, 12))], [(APPLE, (20, 12))])
    s_ok["arm_end"] = home.copy()
    assert T.check(m, s_ok) == []

    # Stuck/extended arm across middle -> FAIL (INCOMPLETE)
    s_stuck = run([(APPLE, (12, 12))], [(APPLE, (20, 12))])
    stuck = home.copy()
    stuck[16:48, 20:52] = True
    s_stuck["arm_end"] = stuck
    cl = T.check(m, s_stuck)
    assert any(c["kind"] == "INCOMPLETE" and "retract" in c["text"] for c in cl)

    # 2) Varying demo end poses (>4% LOO extra) -> guard self-disables (0 false alarms)
    vary_demos = []
    for r0, c0 in ((0, 0), (0, 32), (32, 32)):
        s = run([(APPLE, (12, 12))], [(APPLE, (20, 12))])
        ae = np.zeros((64, 64), bool)
        ae[r0:r0 + 24, c0:c0 + 24] = True
        s["arm_end"] = ae
        vary_demos.append(s)
    m_vary = T.teach(vary_demos, log=None)
    assert "arm_end_union" not in m_vary


def test_milestones_learn_check_and_roundtrip(tmp_path):
    """Mid-run milestones pass held-out good runs (even with shifted timing), catch a skipped mid-run step,
    survive save/load round-trip, and self-disable on chaotic tasks."""
    rng = np.random.default_rng(101)
    stages = [unit(rng.normal(size=D)) for _ in range(5)]  # start, m1, m2, m3, end

    def mk_seq(seq_stages, frames_per=8, noise=0.04):
        chunks = []
        for st in seq_stages:
            for _ in range(frames_per):
                v = unit(st + noise * rng.normal(size=D))
                chunks.append(v)
        return dict(global_=np.stack(chunks, axis=0).astype(np.float32))

    def as_fp(seq_stages, frames_per=8, noise=0.04):
        return {"global": mk_seq(seq_stages, frames_per, noise)["global_"]}

    A_fp = as_fp(stages, frames_per=8)
    L = len(A_fp["global"])
    good_items = []
    for _ in range(3):
        Gf = as_fp(stages, frames_per=8)
        path = [(t, t) for t in range(L)]
        good_items.append((Gf, dict(trim_a=(0, L), trim_b=(0, L), path=path)))

    ms = T._learn_milestones(A_fp, good_items, fps=10)
    assert "milestone_vecs" in ms and len(ms["milestone_bar"]) >= 2

    # Round-trip through save/load
    demos = [run([(APPLE, (12, 12))], [(APPLE, (20, 12))]) for _ in range(3)]
    m = T.teach(demos, log=None)
    m.update(ms)
    p = tmp_path / "ms.teach"
    T.save(m, p)
    m = T.load(p)
    assert "milestone_vecs" in m

    # 1) Held-out good run with shifted timing (slower m1, faster m3) -> 0 MISSED STEP
    B_ok = as_fp(stages, frames_per=10)
    assert T._check_milestones(m, B_ok, (0, len(B_ok["global"])), fps=10) == []

    # 2) Skipped middle stage (stages[2] omitted) -> MISSED STEP
    B_skip = as_fp([stages[0], stages[1], stages[3], stages[4]], frames_per=8)
    cl = T._check_milestones(m, B_skip, (0, len(B_skip["global"])), fps=10)
    assert any(c["kind"] == "MISSED STEP" for c in cl), f"expected MISSED STEP, got {cl}"

    # 3) Chaotic task (unrelated mid-run states per good run) -> milestones self-disable
    chaotic_items = []
    for _ in range(3):
        rand_stages = [unit(rng.normal(size=D)) for _ in range(5)]
        Gf = as_fp(rand_stages, frames_per=8)
        chaotic_items.append((Gf, dict(trim_a=(0, L), trim_b=(0, L), path=[(t, t) for t in range(L)])))
    assert T._learn_milestones(A_fp, chaotic_items, fps=10) == {}


def test_contrastive_bad_teaching_and_roundtrip(tmp_path):
    """Contrastive teaching (--bad) learns a LOO-verified detector from subtle failure examples,
    survives save/load round-trip, has 0 false alarms on good runs, and catches held-out failures."""
    rng = np.random.default_rng(202)
    BAD_OBJ = unit(0.75 * APPLE + 0.66 * unit(rng.normal(size=D)))

    def mk_good(jitter=0.03):
        s = run([(APPLE, (12, 12))], [(APPLE, (20, 12))])
        s["E"] = s["E"] + jitter * rng.normal(size=s["E"].shape).astype(np.float32)
        s["E"] /= np.maximum(np.linalg.norm(s["E"], axis=-1, keepdims=True), 1e-8)
        return s

    def mk_bad(jitter=0.03):
        s = run([(APPLE, (12, 12))], [(BAD_OBJ, (20, 12))])
        s["E"] = s["E"] + jitter * rng.normal(size=s["E"].shape).astype(np.float32)
        s["E"] /= np.maximum(np.linalg.norm(s["E"], axis=-1, keepdims=True), 1e-8)
        return s

    demos = [mk_good() for _ in range(4)]
    bads = [mk_bad()]
    m = T.teach(demos, bad_states=bads, log=None)
    assert "contra_boxes" in m and len(m["contra_boxes"]) >= 1

    # Round-trip save/load
    p = tmp_path / "contra.teach"
    T.save(m, p)
    m = T.load(p)
    assert "contra_boxes" in m

    # Held-out good run -> PASS (0 KNOWN FAILURE)
    cl_ok = T.check(m, mk_good())
    assert not any(c["kind"] == "KNOWN FAILURE" for c in cl_ok), f"false alarm on good run: {cl_ok}"

    # Held-out subtle bad run -> FAIL (caught by KNOWN FAILURE or visual claim)
    cl_bad = T.check(m, mk_bad())
    assert any(c["kind"] in ("KNOWN FAILURE", "WRONG STATE", "WRONG LAYOUT", "UNEXPECTED") for c in cl_bad), f"missed bad run: {cl_bad}"


def test_incremental_update_add_good_and_add_bad(tmp_path):
    """diffvid update (--add-good / --add-bad) absorbs new valid variation to eliminate false alarms
    and locks onto new failure modes without needing the original training videos."""
    rng = np.random.default_rng(303)
    ALT_OBJ = unit(rng.normal(size=D))
    BAD_OBJ = unit(0.75 * APPLE + 0.66 * unit(rng.normal(size=D)))

    def mk_run(obj, dst=(20, 12), jitter=0.03):
        s = run([(APPLE, (12, 12))], [(obj, dst)])
        s["E"] = s["E"] + jitter * rng.normal(size=s["E"].shape).astype(np.float32)
        s["E"] /= np.maximum(np.linalg.norm(s["E"], axis=-1, keepdims=True), 1e-8)
        return s

    # Initial model from 3 good runs
    m = T.teach([mk_run(APPLE) for _ in range(3)], log=None)
    p = tmp_path / "inc.teach"
    T.save(m, p)
    m = T.load(p)

    # 1) New valid variation (ALT_OBJ) initially fails -> --add-good fixes it with 0 false alarms
    s_var = mk_run(ALT_OBJ)
    assert T.check(m, s_var) != []
    m = T.update_model(m, add_good=[s_var], add_good_runs=["var1.mp4"], log=None)
    T.save(m, p)
    m = T.load(p)
    assert m["meta"]["n_runs"] == 4
    assert T.check(m, mk_run(ALT_OBJ)) == []
    assert T.check(m, mk_run(APPLE)) == []

    # 2) --add-bad on a saved model (no original videos!) locks onto BAD_OBJ while keeping good runs green
    m2 = T.teach([mk_run(APPLE) for _ in range(4)], log=None)
    p2 = tmp_path / "inc_bad.teach"
    T.save(m2, p2)
    m2 = T.load(p2)
    m2 = T.update_model(m2, add_bad=[mk_run(BAD_OBJ)], log=None)
    T.save(m2, p2)
    m2 = T.load(p2)
    assert "contra_boxes" in m2 and len(m2["contra_boxes"]) >= 1
    assert not any(c["kind"] == "KNOWN FAILURE" for c in T.check(m2, mk_run(APPLE)))
    cl_bad = T.check(m2, mk_run(BAD_OBJ))
    assert any(c["kind"] in ("KNOWN FAILURE", "WRONG STATE", "WRONG LAYOUT", "UNEXPECTED") for c in cl_bad)


def test_multi_camera_teach_check_and_roundtrip(tmp_path):
    """Multi-camera fusion saves/loads as a single .teach bundle, passes when all cameras pass,
    and catches a failure visible in only one camera while tagging which camera saw it."""
    OBJ2 = unit(np.random.default_rng(77).normal(size=D))
    demos_c1 = [run([(APPLE, (12, 12))], [(APPLE, (20, 12))]) for _ in range(3)]
    demos_c2 = [run([(OBJ2, (10, 10))], [(OBJ2, (22, 18))]) for _ in range(3)]
    bundle = T.teach_multi({"cam1": demos_c1, "cam2": demos_c2}, runs=["ep0", "ep1", "ep2"], log=None)

    p = tmp_path / "multi.teach"
    T.save(bundle, p)
    loaded = T.load(p)
    assert loaded.get("multi_cam") is True
    assert loaded["cams"] == ["cam1", "cam2"]

    # 1) Both cameras good -> PASS
    ok_c1 = run([(APPLE, (12, 12))], [(APPLE, (20, 12))])
    ok_c2 = run([(OBJ2, (10, 10))], [(OBJ2, (22, 18))])
    assert T.check_multi(loaded, {"cam1": ok_c1, "cam2": ok_c2}) == []

    # 2) cam1 looks good, cam2 sees failure (object left behind) -> FAIL tagged [cam2]
    bad_c2 = run([(OBJ2, (10, 10))], [(OBJ2, (10, 10))])
    cl = T.check_multi(loaded, {"cam1": ok_c1, "cam2": bad_c2})
    assert len(cl) >= 1
    assert all(c["cam"] == "cam2" and c["text"].startswith("[cam2]") for c in cl)

    # 3) Multi-camera HTML report renders cleanly
    html_p = tmp_path / "multi.html"
    T.write_multi_report(loaded, [dict(name="ep_fail", claims=cl, end_imgs={"cam1": ok_c1["end_img"], "cam2": bad_c2["end_img"]})], html_p)
    txt = html_p.read_text(encoding="utf-8")
    assert "cam1" in txt and "cam2" in txt and "FAIL" in txt


def test_wrist_moving_camera_teach_check_and_mixed_multicam(tmp_path):
    """Moving/wrist-camera mode verifies DTW-aligned key-moment checkpoints + whole-frame end view + duration timeout
    (never drawing bogus pixel boxes on rotated wrist frames), survives save/load, and fuses with fixed cameras."""
    rng = np.random.default_rng(404)
    stages = [unit(rng.normal(size=D)) for _ in range(5)]
    wrong_end = unit(rng.normal(size=D))

    def mk_wrist(seq_stages, frames_per=6, noise=0.04):
        g_list = [unit(st + noise * rng.normal(size=D)) for st in seq_stages for _ in range(frames_per)]
        img = np.full((64, 64, 3), 160, np.uint8)
        return dict(G_seq=np.stack(g_list).astype(np.float32), start_img=img, end_img=img,
                    n=len(g_list), moving_cam=True)

    # 1) Standalone wrist model + save/load round-trip
    w_demos = [mk_wrist(stages) for _ in range(4)]
    wm = T.teach_wrist(w_demos, runs=["w0", "w1", "w2", "w3"], log=None)
    p = tmp_path / "wrist.teach"
    T.save(wm, p)
    wm = T.load(p)
    assert wm["meta"]["moving_cam"] is True
    assert not any(c["kind"] in T.END_KINDS for c in T.check_wrist(wm, mk_wrist(stages, frames_per=7)))  # mild timing shift -> PASS

    # Skipped mid-run contact checkpoint -> MISSED STEP (box=None)
    cl_skip = T.check_wrist(wm, mk_wrist([stages[0], stages[1], stages[3], stages[4]]))
    assert any(c["kind"] == "MISSED STEP" and c["box"] is None for c in cl_skip), f"expected MISSED STEP, got {cl_skip}"

    # Wrong whole-frame final view -> WRONG STATE (box=None, no fake corner boxes)
    cl_end = T.check_wrist(wm, mk_wrist([stages[0], stages[1], stages[2], stages[3], wrong_end]))
    assert any(c["kind"] == "WRONG STATE" and c["box"] is None for c in cl_end), f"expected WRONG STATE, got {cl_end}"

    # 2) Mixed fixed + wrist multi-camera fusion
    f_demos = [run([(APPLE, (12, 12))], [(APPLE, (20, 12))]) for _ in range(4)]
    bundle = T.teach_multi({"top": f_demos, "right_wrist": w_demos}, runs=["e0", "e1", "e2", "e3"], log=None)
    bp = tmp_path / "mixed.teach"
    T.save(bundle, bp)
    bundle = T.load(bp)
    assert bundle["models"]["right_wrist"]["meta"]["moving_cam"] is True
    assert not bundle["models"]["top"]["meta"].get("moving_cam")

    ok_top = run([(APPLE, (12, 12))], [(APPLE, (20, 12))])
    assert T.check_multi(bundle, {"top": ok_top, "right_wrist": mk_wrist(stages)}) == []
    cl_mix = T.check_multi(bundle, {"top": ok_top, "right_wrist": mk_wrist([stages[0], stages[1], stages[2], stages[3], wrong_end])})
    assert len(cl_mix) >= 1 and all(c["cam"] == "right_wrist" and c["box"] is None for c in cl_mix)










