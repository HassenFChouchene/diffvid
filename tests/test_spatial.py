"""Unit tests for spatial diff categories (SETUP DIFF, MID-RUN DIFF, END DIFF) and neutral HTML diff badge."""
import numpy as np

from rollout_diff.core import lab_grid, spatial_diff
from rollout_diff.report import diff_badge, summary, write_html


def _norm_patches(n, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((1, 256, 32)).astype(np.float32)
    base /= np.linalg.norm(base, axis=-1, keepdims=True)
    return np.repeat(base, n, axis=0)


def test_initial_setup_diff_is_info_and_discounted():
    """Differences already present at t=0 emit informational SETUP DIFF and do not trigger END/MID-RUN DIFF."""
    pa = _norm_patches(30, seed=1)
    pb = pa.copy()
    for r in (10, 11):
        for c in (10, 11):
            pb[:, r * 16 + c] = -pa[:, r * 16 + c]
    path = [(i, i) for i in range(30)]
    sp = spatial_diff(pa, pb, path, (0, 30), (0, 30), fps=10)
    assert [it["kind"] for it in sp["items"]] == ["SETUP DIFF"]
    assert sp["items"][0]["info"] is True
    assert sp["end_score"] < 0.05


def test_mid_run_trajectory_diff_caught_even_when_end_matches():
    """A transient mid-run divergence (frames 8..16) that recovers by the end emits MID-RUN DIFF, not END DIFF."""
    pa = _norm_patches(30, seed=5)
    pb = pa.copy()
    for r in (6, 7):
        for c in (6, 7):
            pb[8:17, r * 16 + c] = -pa[8:17, r * 16 + c]
    path = [(i, i) for i in range(30)]
    sp = spatial_diff(pa, pb, path, (0, 30), (0, 30), fps=10)
    assert [it["kind"] for it in sp["items"]] == ["MID-RUN DIFF"]
    it = sp["items"][0]
    assert it["step"] == 8 and it["end_step"] == 16
    assert sp["end_score"] < 0.05


def test_emergent_end_diff_localized_in_space_and_time():
    """A new region differing from frame 18..29 triggers END DIFF with right box & start step."""
    pa = _norm_patches(30, seed=2)
    pb = pa.copy()
    for r in (8, 9):
        for c in (4, 5):
            pb[18:, r * 16 + c] = -pa[18:, r * 16 + c]
    path = [(i, i) for i in range(30)]
    sp = spatial_diff(pa, pb, path, (0, 30), (0, 30), fps=10)
    assert [it["kind"] for it in sp["items"]] == ["END DIFF"]
    it = sp["items"][0]
    assert 17 <= it["step"] <= 19
    x0, y0, x1, y1 = it["box"]
    assert x0 <= 4 / 16 + 1e-3 and x1 >= 6 / 16 - 1e-3
    assert y0 <= 8 / 16 + 1e-3 and y1 >= 10 / 16 - 1e-3


def test_robot_cells_are_not_compared():
    """An end difference under the robot (arm parked elsewhere) is skipped; one beside it is still an END DIFF."""
    pa = _norm_patches(30, seed=6)
    pb = pa.copy()
    for r, c in ((8, 4), (8, 5), (9, 4), (9, 5)):            # arm cells
        pb[18:, r * 16 + c] = -pa[18:, r * 16 + c]
    path = [(i, i) for i in range(30)]
    ra, rb = np.zeros((30, 16, 16), np.float32), np.zeros((30, 16, 16), np.float32)
    rb[18:, 8:10, 4:6] = 1.0                                   # B's arm covers exactly those cells
    assert spatial_diff(pa, pb, path, (0, 30), (0, 30), fps=10, ra=ra, rb=rb)["items"] == []
    for r, c in ((2, 12), (2, 13), (3, 12), (3, 13)):        # a real world change away from the arm
        pb[18:, r * 16 + c] = -pa[18:, r * 16 + c]
    sp = spatial_diff(pa, pb, path, (0, 30), (0, 30), fps=10, ra=ra, rb=rb)
    assert [it["kind"] for it in sp["items"]] == ["END DIFF"]
    assert sp["items"][0]["box"][0] >= 12 / 16 - 1e-3


def test_arm_passing_over_a_wrong_spot_keeps_its_start_time():
    """A spot wrong from step 10; the arm hides it at steps 20-24 -> END DIFF still starts at step 10, not 25."""
    pa = _norm_patches(40, seed=8)
    pb = pa.copy()
    for r, c in ((10, 6), (10, 7), (11, 6), (11, 7)):
        pb[10:, r * 16 + c] = -pa[10:, r * 16 + c]
    ra, rb = np.zeros((40, 16, 16), np.float32), np.zeros((40, 16, 16), np.float32)
    rb[20:25, 10:12, 6:8] = 1.0
    path = [(i, i) for i in range(40)]
    sp = spatial_diff(pa, pb, path, (0, 40), (0, 40), fps=10, ra=ra, rb=rb)
    assert [it["kind"] for it in sp["items"]] == ["END DIFF"]
    assert 9 <= sp["items"][0]["step"] <= 11


def test_each_separate_end_spot_is_its_own_end_diff():
    """Two wrong spots far apart (two misplaced plates, placed at different times) -> two END DIFFs, own box and time."""
    pa = _norm_patches(40, seed=7)
    pb = pa.copy()
    for r, c in ((10, 1), (10, 2), (11, 1), (11, 2)):
        pb[15:, r * 16 + c] = -pa[15:, r * 16 + c]
    for r, c in ((10, 12), (10, 13), (11, 12), (11, 13)):
        pb[30:, r * 16 + c] = -pa[30:, r * 16 + c]
    path = [(i, i) for i in range(40)]
    ends = [it for it in spatial_diff(pa, pb, path, (0, 40), (0, 40), fps=10)["items"] if it["kind"] == "END DIFF"]
    assert len(ends) == 2
    left, right = sorted(ends, key=lambda it: it["box"][0])
    assert left["box"][2] <= 3 / 16 + 1e-3 and right["box"][0] >= 12 / 16 - 1e-3
    assert 14 <= left["step"] <= 16 and 29 <= right["step"] <= 31


def test_touching_spots_that_changed_at_different_times_are_separate():
    """Two plates put down side by side, 2.5 s apart -> one blob, but two END DIFFs, each with its own box and time."""
    pa = _norm_patches(50, seed=9)
    pb = pa.copy()
    for r in (8, 9):
        for c in (4, 5):
            pb[10:, r * 16 + c] = -pa[10:, r * 16 + c]
        for c in (6, 7):
            pb[35:, r * 16 + c] = -pa[35:, r * 16 + c]
    path = [(i, i) for i in range(50)]
    ends = [it for it in spatial_diff(pa, pb, path, (0, 50), (0, 50), fps=10)["items"] if it["kind"] == "END DIFF"]
    assert len(ends) == 2
    left, right = sorted(ends, key=lambda it: it["box"][0])
    assert left["box"][2] <= 6 / 16 + 1e-3 and right["box"][0] >= 6 / 16 - 1e-3
    assert 9 <= left["step"] <= 11 and 34 <= right["step"] <= 36


def _weaken(pa, pb, cells, t0, cos=0.6, seed=3):
    """B's cells from step t0 on: still like A's, but only `cos` alike (patch diff about 1 - cos)."""
    rng = np.random.default_rng(seed)
    for r, c in cells:
        a = pa[0, r * 16 + c]
        v = rng.standard_normal(a.shape).astype(np.float32)
        v -= (v @ a) * a
        v /= np.linalg.norm(v)
        pb[t0:, r * 16 + c] = cos * a + np.sqrt(1 - cos ** 2) * v


def test_weaker_spot_listed_only_when_the_run_differs_at_the_end():
    """A spot below the END DIFF bar alone keeps the run quiet; next to a clear END DIFF it is listed too."""
    pa = _norm_patches(40, seed=10)
    pb = pa.copy()
    weak = [(3, 3), (3, 4), (4, 3), (4, 4)]
    _weaken(pa, pb, weak, 20)
    path = [(i, i) for i in range(40)]
    assert spatial_diff(pa, pb, path, (0, 40), (0, 40), fps=10)["items"] == []
    for r, c in ((11, 11), (11, 12), (12, 11), (12, 12)):
        pb[15:, r * 16 + c] = -pa[15:, r * 16 + c]
    ends = [it for it in spatial_diff(pa, pb, path, (0, 40), (0, 40), fps=10)["items"] if it["kind"] == "END DIFF"]
    assert len(ends) == 2
    strong, weakest = ends if ends[0]["box"][0] > 0.5 else ends[::-1]
    assert weakest["box"][2] <= 5 / 16 + 1e-3 and 19 <= weakest["step"] <= 21
    assert 14 <= strong["step"] <= 16


def test_color_swap_caught_by_chroma_grid():
    """Same DINOv2 patches, but a new blue vs green region at the end emits END DIFF via CIE Lab chroma."""
    pa = _norm_patches(20, seed=3)
    pb = pa.copy()
    fa = np.full((20, 160, 160, 3), 120, np.uint8)
    fb = fa.copy()
    fa[12:, 40:70, 90:120] = (20, 120, 230)
    fb[12:, 40:70, 90:120] = (30, 200, 70)
    path = [(i, i) for i in range(20)]
    sp = spatial_diff(pa, pb, path, (0, 20), (0, 20), fps=10, la=lab_grid(fa), lb=lab_grid(fb))
    assert [it["kind"] for it in sp["items"]] == ["END DIFF"]
    assert 11 <= sp["items"][0]["step"] <= 13


def test_neutral_diff_badge_vs_gated_html(tmp_path):
    pa = _norm_patches(20, seed=4)
    pb = pa.copy()
    for r in (4, 5):
        for c in (10, 11):
            pb[10:, r * 16 + c] = -pa[10:, r * 16 + c]
    path = [(i, i) for i in range(20)]
    sp = spatial_diff(pa, pb, path, (0, 20), (0, 20), fps=10)
    res = dict(path=path, hunks=[], items=[], trim_a=(0, 20), trim_b=(0, 20),
               len_a=20, len_b=20, fps=10, fp="global", alike=0.22, cost=[0.05] * 20,
               spatial=sp, spatial_items=sp["items"])
    shown, verdict = summary(res, min_s=1.0)
    assert diff_badge(shown, gated=False) == ("1 DIFF", "diff")
    assert diff_badge(shown, gated=True, verdict=verdict) == ("FAIL", "fail")
    fa = np.full((20, 96, 128, 3), 80, np.uint8)
    out = tmp_path / "report.html"
    write_html(res, fa, fa, str(out), "a.mp4", "b.mp4", gated=False)
    html_txt = out.read_text(encoding="utf-8")
    assert "1 DIFF" in html_txt and "spark" in html_txt and "ov-both" in html_txt


def test_open_end_truncation_still_checks_true_final_frames():
    """When DTW open_end stops A early (e.g. B froze before A's final step), true final frames still emit END DIFF."""
    pa = _norm_patches(40, seed=12)
    pb = pa[:25].copy()
    # A changes a spot at frames 32..39 after B already ended at frame 24
    for r in (6, 7):
        for c in (10, 11):
            pa[32:, r * 16 + c] = -pa[0, r * 16 + c]
    path = [(i, i) for i in range(25)]  # DTW open_end stopped at A frame 24 (< 40 - 5)
    sp = spatial_diff(pa, pb, path, (0, 40), (0, 25), fps=10)
    assert [it["kind"] for it in sp["items"]] == ["END DIFF"]
    assert sp["items"][0]["box"][0] >= 10 / 16 - 1e-3


def test_robot_masked_midrun_drops_tiny_specks_and_merges_flickers():
    """Under robot masking, a 1-cell moderate MID-RUN speck is ignored, while two close flickers merge into one."""
    pa = _norm_patches(60, seed=13)
    pb = pa.copy()
    ra = np.zeros((60, 16, 16), np.float32)
    rb = np.zeros((60, 16, 16), np.float32)
    # 1) Tiny 1-cell speck at (2, 2) with moderate score (~0.60) -> dropped under robot masking
    _weaken(pa, pb, [(2, 2)], 0, cos=0.35, seed=20)
    pb[:10, 2 * 16 + 2] = pa[:10, 2 * 16 + 2]
    pb[18:, 2 * 16 + 2] = pa[18:, 2 * 16 + 2]
    path = [(i, i) for i in range(60)]
    assert spatial_diff(pa, pb, path, (0, 60), (0, 60), fps=10, ra=ra, rb=rb)["items"] == []
    # 2) Two real 4-cell flickers at the same spot separated by 1.2 s -> merged into one MID-RUN DIFF
    for r in (10, 11):
        for c in (10, 11):
            pb[20:28, r * 16 + c] = -pa[20:28, r * 16 + c]
            pb[40:48, r * 16 + c] = -pa[40:48, r * 16 + c]
    mids = [it for it in spatial_diff(pa, pb, path, (0, 60), (0, 60), fps=10, ra=ra, rb=rb)["items"]
            if it["kind"] == "MID-RUN DIFF"]
    assert len(mids) == 1
    assert mids[0]["step"] == 20 and mids[0]["end_step"] == 47


def test_trim_idle_preserves_slow_motion_tail():
    """Slow continuous motion (each 0.1 s step < 0.02, but 0.5 s step > 0.03) is NOT chopped off as idle."""
    from rollout_diff.core import trim_idle
    # 10 still frames -> 10 fast frames -> 20 slow drifting frames -> 10 still frames
    angles = np.concatenate([
        np.zeros(10),
        np.linspace(0.0, 2.5, 10),
        np.linspace(2.5, 5.1, 20),  # step ~0.13 rad -> 1 - cos(0.13) = 0.0084 < 0.02, but 5-step = 0.65 rad -> 0.20 > 0.03!
        np.full(10, 5.1),
    ])
    g = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    s, e = trim_idle(g, thr=0.02, lag=1)
    assert s <= 10 and e >= 39
