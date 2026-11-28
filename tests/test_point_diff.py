"""Fast CPU unit tests for LocoTrack-S point-tracking enrichment and HTML trajectory overlays."""
import numpy as np

from rollout_diff.point_diff import enrich_object_diffs, summarize_box_tracks
from rollout_diff.report import write_html


def test_summarize_box_tracks_distinguishes_clean_move_fumble_and_stationary():
    """Verify net_disp, path_len, origin/dest, and moved_at_s on clean move vs back-and-forth fumble vs still."""
    T = 20
    fidx = np.arange(T) * 5  # 2 fps on 10 fps source -> 0..9.5 s
    # Point group 0..2: clean drag from (0.20, 0.30) -> (0.50, 0.30) starting at frame index 6 (t=3.0 s)
    tr = np.zeros((9, T, 2), np.float32)
    cl = np.ones((9, T), bool)
    for i in range(3):
        tr[i, :6] = [0.20, 0.30]
        tr[i, 6:12, 0] = np.linspace(0.20, 0.50, 6)
        tr[i, 6:12, 1] = 0.30
        tr[i, 12:] = [0.50, 0.30]
    # Point group 3..5: back-and-forth fumble around (0.60, 0.50) (high path_len, low net_disp)
    for i in range(3, 6):
        xs = [0.60, 0.60, 0.60, 0.72, 0.72, 0.72, 0.55, 0.55, 0.55, 0.70, 0.70, 0.70, 0.58, 0.58, 0.58, 0.62, 0.62, 0.62, 0.62, 0.62]
        tr[i, :, 0] = xs
        tr[i, :, 1] = 0.50
    # Point group 6..8: stationary object even with brief robot occlusion at frames 16..19
    for i in range(6, 9):
        tr[i, :, :] = [0.75, 0.70]
        cl[i, 16:] = False

    tr_d = dict(tracks=tr, occ=~cl, clear=cl, fidx=fidx, n_orig=100)
    s_move = summarize_box_tracks(tr_d, [0, 1, 2], fps=10)
    s_fumb = summarize_box_tracks(tr_d, [3, 4, 5], fps=10)
    s_still = summarize_box_tracks(tr_d, [6, 7, 8], fps=10)

    assert s_move["net_disp"] >= 0.28 and 3.0 <= s_move["moved_at_s"] <= 4.0
    assert len(s_move["polyline"]) >= 2
    assert s_fumb["path_len"] > s_fumb["net_disp"] + 0.20
    assert s_still["net_disp"] < 0.01 and s_still["moved_at_s"] is None


def test_enrich_object_diffs_and_html_track_overlay(monkeypatch, tmp_path):
    """enrich_object_diffs adds plain-English motion text and track polyline; write_html embeds track safely."""
    import rollout_diff.point_diff as pd_mod

    def fake_track(frames, q_txy, rob=None, max_frames=64, model_pair=None):
        P, T = len(q_txy), 12
        tr = np.zeros((P, T, 2), np.float32)
        for p, (_, x, y) in enumerate(q_txy):
            tr[p, :, 0] = np.linspace(max(0.05, x - 0.25), x, T)
            tr[p, :, 1] = np.linspace(max(0.05, y - 0.15), y, T)
        return dict(tracks=tr, occ=np.zeros((P, T), bool), clear=np.ones((P, T), bool),
                    fidx=np.arange(T) * 5, n_orig=len(frames))

    monkeypatch.setattr(pd_mod, "track_points", fake_track)
    fa = np.zeros((60, 64, 64, 3), np.uint8)
    fb = fa.copy()
    items = [dict(
        kind="OBJECT DIFF", a=[10, 59], b=[10, 59], step=10, end_step=59, peak_step=59,
        score=0.72, thr=0.39, box=[0.6, 0.6, 0.8, 0.8], frames=50, info=False,
        detail="object 1 appeared / left here in B (from B 3.0 s, 20 fine cells)",
    )]
    res = dict(fps=10, path=[(i, i) for i in range(60)], trim_a=(0, 60), trim_b=(0, 60),
               len_a=60, len_b=60, fp="global", alike=0.22, items=[], cost=[0.05] * 60)
    enriched = enrich_object_diffs(fa, fb, items, res)
    assert len(enriched) == 1
    assert "tracked in B (" in enriched[0]["detail"] and "dist " in enriched[0]["detail"]
    assert len(enriched[0]["track"]) >= 2

    res["spatial_items"] = enriched
    out = tmp_path / "tracked.html"
    write_html(res, fa, fb, str(out), "a.mp4", "b.mp4", gated=False)
    html_txt = out.read_text(encoding="utf-8")
    assert "pinnedTrack" in html_txt and "tracked in B (" in html_txt
