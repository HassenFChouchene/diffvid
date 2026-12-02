"""Fast CPU unit tests for video/GIF export (`export.py`) and 3-line Python API (`rollout_diff.diff/batch`)."""
import json
import sys
import types

import cv2
import numpy as np

import rollout_diff as rd
from rollout_diff.export import render_diff_frames, write_video


def _mock_res_and_frames():
    fa = np.full((20, 64, 96, 3), 80, np.uint8)
    fb = np.full((26, 64, 96, 3), 80, np.uint8)
    fb[10:, 20:45, 50:80] = (30, 200, 90)
    path = [(min(i, 19), min(i, 25)) for i in range(26)]
    sp_items = [dict(
        kind="OBJECT DIFF", a=[10, 19], b=[10, 25], step=10, end_step=25, peak_step=25,
        score=0.78, thr=0.39, box=[0.52, 0.31, 0.83, 0.70], frames=16, info=False,
        detail="object 1 appeared / left here in B",
        track=[[0.30, 0.30], [0.50, 0.45], [0.68, 0.52]],
    )]
    tim_items = [dict(kind="MORE TIME", a=[12, 16], b=[12, 22], step=12, slower=6, extra=0, frames=6)]
    res = dict(
        path=path, hunks=[], items=tim_items, trim_a=(0, 20), trim_b=(0, 26),
        len_a=20, len_b=26, fps=10, fp="global", alike=0.22, cost=[0.05] * 26,
        spatial=dict(curve=np.full(26, 0.5, np.float32), heat=np.zeros((26, 16, 16), np.uint8),
                     end_score=0.78, end_thr=0.44, mid_thr=0.52, setup_score=0.05,
                     items=sp_items, peaks=[]),
        spatial_items=sp_items, start_scene_score=0.04, start_scene_warning=None,
    )
    return res, fa, fb


def test_write_video_exports_valid_mp4_and_gif(tmp_path):
    res, fa, fb = _mock_res_and_frames()
    frames, eff_fps = render_diff_frames(res, fa, fb, name_a="good.mp4", name_b="bad.mp4", width=240, min_s=0.5)
    assert len(frames) >= 10 and eff_fps >= 1.0
    assert frames[0].shape[1] == 240 * 2 + 4

    mp4_p = write_video(res, fa, fb, tmp_path / "diff.mp4", width=240, min_s=0.5)
    assert mp4_p.exists() and mp4_p.stat().st_size > 1000
    cap = cv2.VideoCapture(str(mp4_p))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 10
    cap.release()

    gif_p = write_video(res, fa, fb, tmp_path / "diff.gif", width=200, min_s=0.5)
    assert gif_p.exists() and gif_p.stat().st_size > 1000
    assert gif_p.read_bytes()[:6] in (b"GIF87a", b"GIF89a")


def test_python_api_diff_and_wandb_logging(monkeypatch, tmp_path):
    res, fa, fb = _mock_res_and_frames()
    import rollout_diff.core as core_mod

    monkeypatch.setattr(core_mod, "compare", lambda *a, **kw: res)
    d = rd.diff(fa, fb, min_s=0.5)
    assert isinstance(d, rd.DiffResult)
    assert d.n_diffs == 2 and d.active_a == 2.0 and d.active_b == 2.6 and d.active_delta_s == 0.6
    assert "2 DIFFS" in repr(d)

    hp = d.save_html(tmp_path / "r.html")
    vp = d.save_video(tmp_path / "r.mp4", width=200)
    jp = tmp_path / "r.json"
    js = d.to_json(jp)
    assert hp.exists() and vp.exists() and jp.exists()
    assert json.loads(jp.read_text(encoding="utf-8"))["active_delta_s"] == 0.6 and js["summary"] == "2 DIFFS"

    # Mock wandb module cleanly
    logged = {}
    fake_wandb = types.SimpleNamespace(Html=lambda s: ("HTML", len(s)), log=lambda m: logged.update(m))
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    d.log_wandb(prefix="eval")
    assert logged["eval/n_diffs"] == 2 and logged["eval/active_delta_s"] == 0.6
    assert logged["eval/report"][0] == "HTML" and logged["eval/report"][1] > 500


def test_missing_video_gives_clean_error_and_compare_logs(tmp_path):
    import pytest
    from rollout_diff.core import compare, video_frames

    with pytest.raises(FileNotFoundError, match="Video file not found"):
        video_frames(tmp_path / "does_not_exist.mp4")

    rng = np.random.default_rng(0)
    ga = rng.normal(size=(12, 16)).astype(np.float32)
    ga /= np.linalg.norm(ga, axis=1, keepdims=True)
    pa = rng.normal(size=(12, 256, 16)).astype(np.float32)
    pa /= np.linalg.norm(pa, axis=-1, keepdims=True)
    msgs = []
    compare((ga, pa), (ga.copy(), pa.copy()), fps=10, log=msgs.append)
    joined = "\n".join(msgs)
    assert "DINOv2-small" in joined and "DTW" in joined and "spatial visual diff" in joined
