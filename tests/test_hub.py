"""Offline CPU unit tests for Hugging Face Hub / local LeRobot v2.x & v3.0 episode loading and start-scene warnings."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rollout_diff import hub
from rollout_diff.core import compare, load_run, start_scene_score
from rollout_diff.report import write_html


def _write_mp4(path, n_frames=15, color=(40, 120, 200), fps=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for k in range(n_frames):
        im = np.full((48, 64, 3), color, dtype=np.uint8)
        im[4:12, 4 + (k % 20):12 + (k % 20)] = (255, 255, 255)
        vw.write(im)
    vw.release()


def test_is_hub_repo_distinguishes_local_from_hub(tmp_path):
    local = tmp_path / "owner" / "dataset"
    local.mkdir(parents=True)
    assert not hub.is_hub_repo(str(local))
    assert not hub.is_hub_repo(r"C:\data\my_ds")
    assert not hub.is_hub_repo("./local/ds")
    assert hub.is_hub_repo("lerobot/svla_so101_pickplace")
    assert hub.is_hub_repo("villekuosmanen/eval_busybox_left_toggle_up_smolvla_20k")


def test_lerobot_v2_hub_downloads_only_requested_episode(tmp_path, monkeypatch):
    """Hub v2.1 loader fetches ONLY meta/info.json + the 1 episode MP4 and auto-resolves camera names."""
    fake_hub = tmp_path / "hub_v2"
    info = {
        "codebase_version": "v2.1",
        "fps": 10,
        "chunks_size": 1000,
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.top": {"dtype": "video"},
            "observation.images.wrist": {"dtype": "video"},
        },
    }
    (fake_hub / "meta").mkdir(parents=True)
    (fake_hub / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    _write_mp4(fake_hub / "videos/chunk-000/observation.images.top/episode_000003.mp4", n_frames=12, color=(10, 200, 10))
    _write_mp4(fake_hub / "videos/chunk-000/observation.images.top/episode_000004.mp4", n_frames=12, color=(200, 10, 10))

    fetched = []
    def fake_dl(repo_id, filename):
        fetched.append((repo_id, filename))
        return fake_hub / filename

    monkeypatch.setattr(hub, "_hf_download", fake_dl)
    frames = load_run("demo_org/fake_v2_ds#3", fps=10, cam="side")  # 'side' missing -> auto-picks 'top' (non-wrist!)
    assert len(frames) == 12
    assert fetched == [
        ("demo_org/fake_v2_ds", "meta/info.json"),
        ("demo_org/fake_v2_ds", "videos/chunk-000/observation.images.top/episode_000003.mp4"),
    ]


def test_lerobot_v3_multishard_downloads_only_needed_shard_and_video(tmp_path, monkeypatch):
    """Hub v3.0 loader searches multi-shard episode parquets and slices only the requested packed episode."""
    fake_hub = tmp_path / "hub_v3"
    info = {
        "codebase_version": "v3.0",
        "fps": 10,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {"observation.images.side": {"dtype": "video"}},
    }
    (fake_hub / "meta/episodes/chunk-000").mkdir(parents=True)
    (fake_hub / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")
    # Shard 0 has episodes 0..1; Shard 1 has episode 5 starting at 1.0 s (length 8) inside file-001.mp4
    pd.DataFrame([
        {"episode_index": 0, "length": 10, "videos/observation.images.side/chunk_index": 0,
         "videos/observation.images.side/file_index": 0, "videos/observation.images.side/from_timestamp": 0.0},
    ]).to_parquet(fake_hub / "meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame([
        {"episode_index": 5, "length": 8, "videos/observation.images.side/chunk_index": 0,
         "videos/observation.images.side/file_index": 1, "videos/observation.images.side/from_timestamp": 1.0},
    ]).to_parquet(fake_hub / "meta/episodes/chunk-000/file-001.parquet")
    _write_mp4(fake_hub / "videos/observation.images.side/chunk-000/file-001.mp4", n_frames=25, color=(50, 80, 220))

    fetched = []
    def fake_dl(repo_id, filename):
        fetched.append(filename)
        return fake_hub / filename

    monkeypatch.setattr(hub, "_hf_download", fake_dl)
    monkeypatch.setattr(hub, "_hf_list_files", lambda repo_id: [
        "meta/info.json",
        "meta/episodes/chunk-000/file-000.parquet",
        "meta/episodes/chunk-000/file-001.parquet",
        "videos/observation.images.side/chunk-000/file-000.mp4",
        "videos/observation.images.side/chunk-000/file-001.mp4",
    ])
    frames = load_run("demo_org/fake_v3_ds#5", fps=10, cam="side")
    assert len(frames) == 8
    assert "videos/observation.images.side/chunk-000/file-000.mp4" not in fetched
    assert "videos/observation.images.side/chunk-000/file-001.mp4" in fetched


def test_start_scene_warning_triggers_on_different_layouts_and_renders_banner(tmp_path):
    """Identical start frames -> no warning; shifted/different start layout -> warning banner in CLI & HTML."""
    rng = np.random.default_rng(42)
    base_g = rng.standard_normal((20, 32)).astype(np.float32)
    base_g /= np.linalg.norm(base_g, axis=-1, keepdims=True)
    base_p = rng.standard_normal((20, 256, 32)).astype(np.float32)
    base_p /= np.linalg.norm(base_p, axis=-1, keepdims=True)

    # Same start scene (and tiny 2x2 noise) -> no warning
    res_same = compare((base_g, base_p), (base_g, base_p), fps=10, spatial=False)
    assert res_same["start_scene_warning"] is None
    sm, sg = start_scene_score(base_p[0], base_p[0], base_g[0], base_g[0])
    assert sm < 0.05 and sg < 0.05

    # Different start scene (major layout change across half the scene) -> warning banner rendered in HTML
    pb = base_p.copy()
    gb = base_g.copy()
    pb[:, :128] = -base_p[:, :128]
    gb[0] = -base_g[0]
    res_diff = compare((base_g, base_p), (gb, pb), fps=10, spatial=False)
    assert res_diff["start_scene_warning"] is not None
    assert "Start scenes differ" in res_diff["start_scene_warning"]

    fa = np.full((20, 64, 64, 3), 90, np.uint8)
    out = tmp_path / "warn_report.html"
    write_html(res_diff, fa, fa, str(out), "a.mp4", "b.mp4")
    html_txt = out.read_text(encoding="utf-8")
    assert "warn-banner" in html_txt and "Start scenes differ" in html_txt


def test_space_app_helpers_enforce_duration_limit_and_iframe_js(tmp_path):
    """Space app helpers run offline without Gradio: 30 s cap blocks long clips and iframe preserves JS."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("space_app", Path(__file__).resolve().parent.parent / "space/app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    short_mp4 = tmp_path / "short.mp4"
    long_mp4 = tmp_path / "long.mp4"
    _write_mp4(short_mp4, n_frames=20, fps=10)   # 2.0 s
    _write_mp4(long_mp4, n_frames=350, fps=10)   # 35.0 s
    assert mod.validate_uploads(str(short_mp4), str(short_mp4), max_seconds=30.0) is None
    err = mod.validate_uploads(str(short_mp4), str(long_mp4), max_seconds=30.0)
    assert err is not None and "30 s" in err

    iframe = mod.report_iframe("<html><script>alert(1)</script></html>")
    assert "<iframe srcdoc=" in iframe and "allow-scripts" in iframe and "&lt;script&gt;" in iframe

    first_ex = next(iter(mod.EXAMPLES))
    ex_iframe, ex_path = mod.load_example_html(first_ex)
    assert Path(ex_path).exists() and "<iframe srcdoc=" in ex_iframe


def test_camera_resolution_auto_singular_and_deduped(tmp_path):
    """Auto camera selection lists available cameras, handles singular observation.image, and deduplicates per repo."""
    info_multi = {
        "features": {
            "observation.images.wrist": {"dtype": "video"},
            "observation.images.logitech_1": {"dtype": "video"},
            "observation.images.logitech_2": {"dtype": "video"},
        }
    }
    msgs = []
    assert hub._resolve_cam_key(info_multi, None, log=msgs.append) == "observation.images.logitech_1"
    assert "logitech_1" in msgs[0] and "logitech_2" in msgs[0] and "--cam" in msgs[0]

    # Deduplicated when source is passed repeatedly (e.g. 6 episodes of same dataset)
    hub._CAM_NOTED.clear()
    dedup = []
    for _ in range(4):
        hub._resolve_cam_key(info_multi, None, log=dedup.append, source="org/ds_dedup")
    assert len(dedup) == 1

    # Explicit unknown camera lists available names and switches to non-wrist camera
    miss = []
    assert hub._resolve_cam_key(info_multi, "top", log=miss.append) == "observation.images.logitech_1"
    assert "not in dataset" in miss[0] and "logitech_2" in miss[0]

    # Singular image keys (e.g. observation.image / observation.image2) work with both auto and exact --cam
    info_singular = {
        "features": {
            "observation.image": {"dtype": "video"},
            "observation.image2": {"dtype": "video"},
        }
    }
    assert hub._resolve_cam_key(info_singular, "observation.image2", log=None) == "observation.image2"
    assert hub._resolve_cam_key(info_singular, None, log=None) == "observation.image"

    # list_cameras reads local meta/info.json cleanly
    ds = tmp_path / "local_ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta/info.json").write_text(json.dumps(info_multi), encoding="utf-8")
    assert hub.list_cameras(str(ds)) == ["wrist", "logitech_1", "logitech_2"]
