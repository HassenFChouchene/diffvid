"""Fast CPU unit tests for OBJECT DIFF and ARM DIFF channels."""
import numpy as np

from rollout_diff.arm_diff import compare_arms
from rollout_diff.object_diff import _summarize_track, compare_objects, merge_channel_items
from rollout_diff.report import diff_badge, summary


def test_arm_diff_catches_divergent_path_and_ignores_small_wobble():
    """On an arm-only task (no world change in A), sustained divergent arm path -> ARM DIFF; identical arm -> quiet."""
    n = 40
    rng = np.random.default_rng(7)
    base_patch = rng.standard_normal((16, 16, 16)).astype(np.float32)
    base_patch /= np.linalg.norm(base_patch, axis=-1, keepdims=True)
    pa = np.broadcast_to(base_patch, (n, 16, 16, 16)).copy()
    pb_ok = pa.copy()
    pb_bad = pa.copy()

    ra = np.zeros((n, 16, 16), np.float32)
    rb_ok = np.zeros((n, 16, 16), np.float32)
    rb_bad = np.zeros((n, 16, 16), np.float32)

    # Moving arm in A reaches [5:9, 3:6] during frames 10..32
    ra[:, 0:4, 6:10] = 1.0
    ra[10:33, 5:9, 3:6] = 1.0
    rb_ok[:, 0:4, 6:10] = 1.0
    rb_ok[10:33, 5:9, 3:6] = 1.0
    # Bad run B: arm diverges strongly inside [6:10, 11:14] during frames 15..25
    rb_bad[:, 0:4, 6:10] = 1.0
    rb_bad[10:33, 6:10, 11:14] = 1.0
    pb_bad[15:26, 6:10, 11:14] = -pa[15:26, 6:10, 11:14]

    path = [(i, i) for i in range(n)]
    res = dict(fps=10, path=path, trim_a=(0, n), trim_b=(0, n))
    fa = np.zeros((n, 64, 64, 3), np.uint8)

    assert compare_arms(fa, fa, res, ra=ra, rb=rb_ok, pa=pa.reshape(n, 256, -1), pb=pb_ok.reshape(n, 256, -1)) == []
    bad = compare_arms(fa, fa, res, ra=ra, rb=rb_bad, pa=pa.reshape(n, 256, -1), pb=pb_bad.reshape(n, 256, -1))
    assert len(bad) == 1
    assert bad[0]["kind"] == "ARM DIFF"
    assert bad[0]["b"][0] <= 17 and bad[0]["b"][1] >= 24
    assert bad[0]["box"] is not None


def test_summarize_track_counts_multiple_moves_and_ignores_robot_occlusion():
    """Dropped-and-repicked object counts 2+ moves; brief robot occlusion does NOT count as lost or moved."""
    n = 50
    areas = np.full(n, 400, np.int32)
    # Object starts at [0.2, 0.2, 0.3, 0.3], drops to [0.5, 0.5, 0.6, 0.6] at f=12..24,
    # then moves to final spot [0.7, 0.2, 0.8, 0.3] at f=30..49
    boxes = [[0.2, 0.2, 0.3, 0.3]] * 12 + [[0.5, 0.5, 0.6, 0.6]] * 15 + [[0.7, 0.2, 0.8, 0.3]] * 23
    rob = np.zeros((n, 16, 16), np.float32)
    # Simulate robot covering the object during frames 20..22 (should be ignored cleanly)
    rob[20:23, :, :] = 1.0
    s = _summarize_track(dict(areas=areas, boxes=boxes, seed_box=boxes[0]), rob, fps=10)
    assert not s["lost"]
    assert len(s["moves"]) == 2
    assert s["end"]["box"] == [0.7, 0.2, 0.8, 0.3]


def test_report_supports_object_diff_and_arm_diff_kinds():
    base = dict(fps=10, trim_a=(0, 20), trim_b=(0, 20), items=[], len_a=20, len_b=20)
    res = dict(base, spatial_items=[
        dict(kind="OBJECT DIFF", a=[5, 19], b=[5, 19], step=5, end_step=19, peak_step=10,
             score=0.9, box=[0.4, 0.6, 0.5, 0.7], info=False, detail="object 1 moved 3 times in B vs 1 in A"),
        dict(kind="ARM DIFF", a=[2, 15], b=[2, 15], step=2, end_step=15, peak_step=8,
             score=0.7, box=[0.5, 0.2, 0.8, 0.6], info=False, detail="arm path diverges from A"),
    ])
    shown, verdict = summary(res)
    assert verdict == "FAIL"
    assert diff_badge(shown)[0] == "2 DIFFS"


def test_compare_objects_detects_moved_object_and_discounts_setup():
    """32x32 compare_objects detects both spots of a moved object, pairs them as moved, and ignores setup diffs."""
    rng = np.random.default_rng(11)
    # Coherent table surface vector (+ small spatial texture) and a distinct object vector
    bg_vec = rng.standard_normal(16).astype(np.float32)
    bg_vec /= np.linalg.norm(bg_vec)
    bg = bg_vec[None, None, :] + 0.05 * rng.standard_normal((32, 32, 16)).astype(np.float32)
    bg /= np.linalg.norm(bg, axis=-1, keepdims=True)
    obj_vec = -bg_vec  # distinct from the table surface
    # Start plates: object at [10:15, 6:11]; plus a setup diff at [2:6, 2:6] already present in B at t=0
    Fa0 = bg.copy()
    Fa0[10:15, 6:11] = obj_vec
    Fb0 = Fa0.copy()
    Fb0[2:6, 2:6] = -bg[2:6, 2:6]
    # End plates: A unchanged; B moves the object from [10:15, 6:11] -> [18:23, 20:25]
    Fa1 = Fa0.copy()
    Fb1 = Fb0.copy()
    Fb1[10:15, 6:11] = bg[10:15, 6:11]
    Fb1[18:23, 20:25] = obj_vec

    dummy_im = np.zeros((64, 64, 3), np.uint8)
    valid = np.ones((64, 64), bool)
    pl = dict(start_plate=dummy_im, end_plate=dummy_im, valid_start=valid, valid_end=valid, valid_world=valid)
    res = dict(fps=10, path=[(i, i) for i in range(25)], trim_a=(0, 25), trim_b=(0, 25))
    items = compare_objects(None, None, res, plates_tokens=(pl, pl, Fa0, Fa1, Fb0, Fb1))
    assert len(items) == 2
    assert all(it["kind"] == "OBJECT DIFF" for it in items)
    # Setup diff at [2:6, 2:6] (x < 0.2, y < 0.2) must NOT be reported
    assert all(not (it["box"][0] < 0.15 and it["box"][1] < 0.15) for it in items)
    details = " | ".join(it["detail"] for it in items)
    assert "moved here in B" in details and "moved away from here in B" in details


def test_merge_channel_items_upgrades_overlapping_end_diffs_without_duplicates():
    """One OBJECT DIFF collapses overlapping 16x16 END DIFF fragments, keeps onset, and dedups ARM DIFF."""
    sp = [
        dict(kind="END DIFF", a=[10, 49], b=[12, 49], step=12, end_step=49, peak_step=49,
             score=0.65, box=[0.1, 0.5, 0.3, 0.7], frames=38),
        dict(kind="END DIFF", a=[20, 49], b=[22, 49], step=22, end_step=49, peak_step=49,
             score=0.55, box=[0.2, 0.5, 0.4, 0.7], frames=28),
    ]
    objs = [
        dict(kind="OBJECT DIFF", a=[49, 49], b=[49, 49], step=49, end_step=49, peak_step=49,
             score=0.72, box=[0.1, 0.5, 0.4, 0.7], frames=1, detail="object 1 appeared"),
    ]
    arms = [
        # Overlaps the OBJECT DIFF -> dropped
        dict(kind="ARM DIFF", a=[30, 49], b=[30, 49], step=30, end_step=49, peak_step=40,
             score=0.80, box=[0.15, 0.52, 0.38, 0.68], frames=20, detail="arm overlap"),
        # Distinct region -> kept
        dict(kind="ARM DIFF", a=[5, 15], b=[5, 15], step=5, end_step=15, peak_step=10,
             score=0.75, box=[0.7, 0.1, 0.9, 0.3], frames=11, detail="arm distinct"),
    ]
    merged = merge_channel_items(sp, obj_items=objs, arm_items=arms, fps=10)
    kinds = [it["kind"] for it in merged]
    assert kinds == ["OBJECT DIFF", "ARM DIFF"]
    # Inherited earliest onset step=12 from replaced END DIFF fragments
    assert merged[0]["step"] == 12 and merged[0]["b"] == [12, 49]
    assert merged[1]["detail"] == "arm distinct"


def test_multilayer_and_multiref_memory_bank_suppresses_normal_variation():
    """Dinomaly 4D multi-layer tokens + AnomalyDINO extra_goods_tokens suppress normal variation while keeping real diffs."""
    rng = np.random.default_rng(19)
    bg_vec = rng.standard_normal(16).astype(np.float32)
    bg_vec /= np.linalg.norm(bg_vec)
    bg = np.broadcast_to(bg_vec, (2, 32, 32, 16)).copy()  # L=2 layers (e.g. blocks 9 & 11)
    var_vec = -bg_vec
    real_vec = rng.standard_normal(16).astype(np.float32)
    real_vec -= np.dot(real_vec, bg_vec) * bg_vec
    real_vec /= np.linalg.norm(real_vec)

    # Good ref A has nothing extra; good ref G2 naturally places an item at [4:10, 4:10]
    Fa0 = bg.copy(); Fa1 = bg.copy()
    Fg0 = bg.copy(); Fg1 = bg.copy(); Fg1[:, 4:10, 4:10] = var_vec
    # Run B has BOTH the harmless variation [4:10, 4:10] (seen in G2) AND a real extra object at [18:24, 18:24]
    Fb0 = bg.copy(); Fb1 = bg.copy()
    Fb1[:, 4:10, 4:10] = var_vec
    Fb1[:, 18:24, 18:24] = real_vec

    dummy_im = np.zeros((64, 64, 3), np.uint8)
    valid = np.ones((64, 64), bool)
    pl = dict(start_plate=dummy_im, end_plate=dummy_im, valid_start=valid, valid_end=valid, valid_world=valid)
    res = dict(fps=10, path=[(i, i) for i in range(20)], trim_a=(0, 20), trim_b=(0, 20))

    # 1-ref sees both spots (2 diffs)
    one_ref = compare_objects(None, None, res, plates_tokens=(pl, pl, Fa0, Fa1, Fb0, Fb1))
    assert len(one_ref) == 2

    # 2-ref memory bank (A + G2) suppresses [4:10, 4:10] and reports ONLY the real diff at [18:24, 18:24]
    multi_ref = compare_objects(None, None, res, plates_tokens=(pl, pl, Fa0, Fa1, Fb0, Fb1),
                                extra_goods_tokens=[(pl, Fg0, Fg1)])
    assert len(multi_ref) == 1
    assert multi_ref[0]["box"][0] >= 0.5 and multi_ref[0]["box"][1] >= 0.5


def test_multiref_does_not_cancel_unmoved_object_with_shifted_start():
    """When good runs start with objects at shifted spots and ALWAYS clear the table, an unmoved object in B is kept."""
    rng = np.random.default_rng(23)
    bg_vec = rng.standard_normal(16).astype(np.float32)
    bg_vec /= np.linalg.norm(bg_vec)
    bg = np.broadcast_to(bg_vec, (2, 32, 32, 16)).copy()
    plate_vec = -bg_vec

    # Good ref A starts with a plate at [6:12, 6:12] and clears it by end
    Fa0, Fa1 = bg.copy(), bg.copy()
    Fa0[:, 6:12, 6:12] = plate_vec
    # Good ref G2 starts with a plate at [14:20, 14:20] (same spot as B!) and ALSO clears it by end
    Fg0, Fg1 = bg.copy(), bg.copy()
    Fg0[:, 14:20, 14:20] = plate_vec
    # Run B starts with a plate at [14:20, 14:20] and FAILS to clear it (still sitting there at end!)
    Fb0 = Fg0.copy()
    Fb1 = Fg0.copy()

    dummy_im = np.zeros((64, 64, 3), np.uint8)
    valid = np.ones((64, 64), bool)
    pl = dict(start_plate=dummy_im, end_plate=dummy_im, valid_start=valid, valid_end=valid, valid_world=valid)
    res = dict(fps=10, path=[(i, i) for i in range(20)], trim_a=(0, 20), trim_b=(0, 20))

    # 1-ref (A only) NOW rescues the shifted-start unmoved plate via object-centric matching!
    single = compare_objects(None, None, res, plates_tokens=(pl, pl, Fa0, Fa1, Fb0, Fb1))
    assert len(single) == 1 and "did not move in B" in single[0]["detail"]
    # Multi-ref (A + G2) ALSO catches it even when B's unmoved object looks completely different from A's object
    other_vec = rng.standard_normal(16).astype(np.float32)
    other_vec -= np.dot(other_vec, bg_vec) * bg_vec
    other_vec /= np.linalg.norm(other_vec)
    Fg0_o, Fb0_o = bg.copy(), bg.copy()
    Fg0_o[:, 14:20, 14:20] = other_vec
    Fb0_o[:, 14:20, 14:20] = other_vec
    assert compare_objects(None, None, res, plates_tokens=(pl, pl, Fa0, Fa1, Fb0_o, Fb0_o)) == []
    multi = compare_objects(None, None, res, plates_tokens=(pl, pl, Fa0, Fa1, Fb0_o, Fb0_o),
                            extra_goods_tokens=[(pl, Fg0_o, Fg1)])
    assert len(multi) == 1
    assert 0.35 <= multi[0]["box"][0] <= 0.50 and 0.35 <= multi[0]["box"][1] <= 0.50


def test_multiref_stuck_arm_fires_only_when_all_good_runs_return_home():
    """Multi-ref stuck-arm check catches B stuck over the workspace when A + G2 both park at home, and skips varying tasks."""
    n = 30
    path = [(i, i) for i in range(n)]
    res = dict(fps=10, path=path, trim_a=(0, n), trim_b=(0, n))
    fa = np.zeros((n, 64, 64, 3), np.uint8)

    # Good runs A and G2 start at [0:4, 6:10], reach out mid-run, and BOTH return cleanly to [0:4, 6:10] at end
    ra = np.zeros((n, 16, 16), np.float32)
    ra[:, 0:4, 6:10] = 1.0
    ra[8:20, 4:10, 6:10] = 1.0
    rg = ra.copy()
    # Bad run B stays stuck stretched out at [6:12, 8:14] through the end
    rb_stuck = np.zeros((n, 16, 16), np.float32)
    rb_stuck[:8, 0:4, 6:10] = 1.0
    rb_stuck[8:, 6:12, 8:14] = 1.0

    # Even with joints_only=True and has_end_diff=True, multi-ref consensus catches the stuck arm!
    stuck = compare_arms(fa, fa, res, ra=ra, rb=rb_stuck, has_end_diff=True, joints_only=True, extra_ra=[rg])
    assert len(stuck) == 1 and stuck[0]["kind"] == "ARM DIFF" and stuck[0].get("stuck_end") is True
    # Good run B returning home -> quiet!
    assert compare_arms(fa, fa, res, ra=ra, rb=rg, has_end_diff=False, joints_only=True, extra_ra=[rg]) == []
    # When good runs disagree on end pose (G2 ends elsewhere), auto-skip -> 0 false alarms!
    rg_var = rb_stuck.copy()
    assert compare_arms(fa, fa, res, ra=ra, rb=rb_stuck, has_end_diff=False, joints_only=True, extra_ra=[rg_var]) == []


def test_compare_objects_accepts_build_plates_dict_without_valid_end():
    """Public --channels mode (no --mask-model) uses build_plates() which sets valid_world (not valid_end)."""
    rng = np.random.default_rng(19)
    bg_vec = rng.standard_normal(16).astype(np.float32)
    bg_vec /= np.linalg.norm(bg_vec)
    bg = np.broadcast_to(bg_vec, (32, 32, 16)).copy()
    Fa0, Fa1, Fb0, Fb1 = bg.copy(), bg.copy(), bg.copy(), bg.copy()
    Fb1[12:18, 12:18] = -bg_vec
    dummy_im = np.zeros((64, 64, 3), np.uint8)
    pl_world_only = dict(start_plate=dummy_im, end_plate=dummy_im, valid_world=np.ones((64, 64), bool))
    res = dict(fps=10, path=[(i, i) for i in range(15)], trim_a=(0, 15), trim_b=(0, 15))
    items = compare_objects(None, None, res, plates_tokens=(pl_world_only, pl_world_only, Fa0, Fa1, Fb0, Fb1))
    assert len(items) == 1 and items[0]["kind"] == "OBJECT DIFF"
