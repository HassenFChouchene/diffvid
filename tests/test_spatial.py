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
