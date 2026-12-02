"""Fast CPU unit tests for `rollout-diff batch` pair resolution, dashboard HTML, Markdown, and caching."""
import json
import re

import numpy as np
import pytest

from rollout_diff.batch import (
    _memoize_robot_mask,
    format_markdown,
    match_starts,
    parse_episodes,
    resolve_batch_pairs,
    run_batch,
    summarize_batch,
)


def test_parse_episodes_ranges_lists_and_defaults():
    assert parse_episodes("0-3") == [0, 1, 2, 3]
    assert parse_episodes("0, 2, 5..7, 2") == [0, 2, 5, 6, 7]
    assert parse_episodes(None, total=5) == [0, 1, 2, 3, 4]
    assert parse_episodes(None, total=50, default_limit=10) == list(range(10))
    with pytest.raises(ValueError):
        parse_episodes("abc")


def test_resolve_batch_pairs_all_modes(tmp_path):
    # 1) Single ref vs folder (skips self if inside folder; natural sorting)
    d_eval = tmp_path / "eval"
    d_eval.mkdir()
    for name in ("ep10.mp4", "ep2.mp4", "ep1.mp4"):
        (d_eval / name).write_bytes(b"0")
    pairs = resolve_batch_pairs(str(d_eval / "ep1.mp4"), str(d_eval))
    assert [p["label"] for p in pairs] == ["ep2", "ep10"]

    # 2) Folder vs folder: matches common stems first
    d_a, d_b = tmp_path / "ckpt_a", tmp_path / "ckpt_b"
    d_a.mkdir(); d_b.mkdir()
    for name in ("run_01.mp4", "run_02.mp4", "only_a.mp4"):
        (d_a / name).write_bytes(b"0")
    for name in ("run_02.mp4", "run_01.mp4", "only_b.mp4"):
        (d_b / name).write_bytes(b"0")
    pairs_ff = resolve_batch_pairs(str(d_a), str(d_b))
    assert [p["label"] for p in pairs_ff] == ["run_01", "run_02"]

    # 3) Folder vs folder: positional fallback when stems differ
    d_c = tmp_path / "ckpt_c"
    d_c.mkdir()
    (d_c / "x1.mp4").write_bytes(b"0")
    (d_c / "x2.mp4").write_bytes(b"0")
    pairs_pos = resolve_batch_pairs(str(d_a), str(d_c), max_pairs=1)
    assert len(pairs_pos) == 1 and pairs_pos[0]["b"].endswith("x1.mp4")

    # 4) Local LeRobot dataset vs LeRobot dataset
    for ds_name in ("ds_a", "ds_b"):
        meta = tmp_path / ds_name / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text(json.dumps({"total_episodes": 5}), encoding="utf-8")
    pairs_ds = resolve_batch_pairs(str(tmp_path / "ds_a"), str(tmp_path / "ds_b"), episodes="1-3")
    assert [(p["id"], p["a"].endswith("#1") or p["a"].endswith("#2") or p["a"].endswith("#3")) for p in pairs_ds] == [
        ("ep001", True), ("ep002", True), ("ep003", True)
    ]

    # 5) Single ref vs HF Hub LeRobot repo
    pairs_hub = resolve_batch_pairs("owner/ds#0", "owner/ds", episodes="2,4")
    assert [(p["id"], p["a"], p["b"]) for p in pairs_hub] == [
        ("ep002", "owner/ds#0", "owner/ds#2"),
        ("ep004", "owner/ds#0", "owner/ds#4"),
    ]


def test_memoize_robot_mask_computes_reference_once():
    calls = []

    def fake_mask(frames, idx, mot):
        calls.append((id(frames), int(idx[0]), int(idx[-1])))
        return np.zeros((len(idx), 16, 16), dtype=bool)

    wrapped = _memoize_robot_mask(fake_mask)
    fa = np.zeros((20, 32, 32, 3), np.uint8)
    fb = np.zeros((20, 32, 32, 3), np.uint8)
    idx = np.arange(20)
    wrapped(fa, idx, None)
    wrapped(fa, idx, None)  # cache hit!
    wrapped(fb, idx, None)  # different array -> computed once
    assert len(calls) == 2


def test_run_batch_writes_dashboard_markdown_json_and_handles_errors(monkeypatch, tmp_path):
    import rollout_diff.batch as batch_mod

    def fake_load(spec, fps=10, cam="side"):
        if "broken" in spec:
            raise RuntimeError("corrupt video stream")
        n = 30 if "slow" not in spec else 50
        return np.full((n, 48, 64, 3), 120, np.uint8)

    def fake_compare(fa, fb, fps=10, **kw):
        n_a, n_b = len(fa), len(fb)
        path = [(min(i, n_a - 1), min(i, n_b - 1)) for i in range(max(n_a, n_b))]
        sp_items = []
        tim_items = []
        end_score = 0.10
        if "slow" in kw.get("spec_b", ""):
            end_score = 0.72
            sp_items = [dict(
                kind="OBJECT DIFF", a=[10, n_a - 1], b=[10, n_b - 1], step=10, end_step=len(path) - 1,
                peak_step=len(path) - 1, score=0.72, thr=0.39, box=[0.4, 0.4, 0.7, 0.7], frames=40,
                info=False, detail="object 1 left on table in B",
            )]
            tim_items = [dict(kind="MORE TIME", a=[15, 25], b=[15, 45], step=15, slower=20, extra=0, frames=20)]
        return dict(
            path=path, hunks=[], items=tim_items, trim_a=(0, n_a), trim_b=(0, n_b),
            len_a=n_a, len_b=n_b, fps=fps, fp="global", alike=0.22, cost=[0.05] * len(path),
            spatial=dict(curve=np.full(len(path), end_score, np.float32),
                         heat=np.zeros((len(path), 16, 16), np.uint8),
                         end_score=end_score, end_thr=0.44, mid_thr=0.52, setup_score=0.05,
                         items=sp_items, peaks=[]),
            spatial_items=sp_items, start_scene_score=0.05, start_scene_warning=None,
        )

    loads = []
    monkeypatch.setattr(batch_mod, "load_run", lambda spec, **kw: (loads.append(spec), fake_load(spec, **kw))[1])
    monkeypatch.setattr(batch_mod, "compare", fake_compare)

    pairs = [
        dict(id="ep_clean", label="ep_clean", a="ref.mp4", b="clean.mp4"),
        dict(id="ep_slow_fail", label="ep_slow_fail", a="ref.mp4", b="slow_fail.mp4"),
        dict(id="ep_broken", label="ep_broken", a="ref.mp4", b="broken.mp4"),
        dict(id="ep_far", label="ep_far", a="ref.mp4", b="far.mp4", skip="no A run starts like this one"),
    ]
    out_dir = tmp_path / "dash"
    res = run_batch(pairs, out_dir, name_a="ref.mp4", name_b="eval/", log=None)

    st = res["stats"]
    assert st["total"] == 4 and st["n_ok"] == 2 and st["n_clean"] == 1 and st["n_diff"] == 1 and st["n_error"] == 1
    assert st["n_skipped"] == 1 and st["clean_pct"] == 50.0
    assert loads.count("ref.mp4") == 1 and "far.mp4" not in loads   # reused reference loaded once; skipped never loaded
    assert st["kind_counts"]["OBJECT DIFF"] == 1 and st["kind_counts"]["MORE TIME"] == 1
    assert st["n_slower"] == 1

    # Verify all artifacts exist and dashboard HTML embeds valid JSON + links
    assert (out_dir / "ep_clean.html").exists()
    assert (out_dir / "ep_slow_fail.html").exists()
    assert not (out_dir / "ep_broken.html").exists()
    idx_html = (out_dir / "index.html").read_text(encoding="utf-8")
    m = re.search(r"const D = (\{.*?\});", idx_html)
    assert m is not None
    embedded = json.loads(m.group(1))
    assert len(embedded["records"]) == 4
    assert "ep_slow_fail.html" in idx_html and "Filter episodes" in idx_html
    assert "Conclusion" in idx_html and "B differs from A in 1 of 2 compared episodes" in idx_html

    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "| `ep_slow_fail` |" in md and "| `ep_clean` |" in md and "| `ep_broken` | ERROR |" in md
    assert "| `ep_far` | SKIPPED |" in md and "**Conclusion:**" in md and "Look first at ep_slow_fail" in md

    js = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert js["stats"]["n_diff"] == 1 and len(js["records"]) == 4 and js["conclusion"]


def test_match_starts_pairs_nearest_start_and_skips_unmatched():
    rng = np.random.default_rng(0)
    unit = lambda v: (v / np.linalg.norm(v)).astype(np.float32)
    scene1, scene2 = rng.normal(size=(256, 8)).astype(np.float32), rng.normal(size=(256, 8)).astype(np.float32)
    g1, g2, g3 = unit(rng.normal(size=8)), unit(rng.normal(size=8)), unit(rng.normal(size=8))
    fps_by_spec = {
        "A1": (g1, scene1), "A2": (g2, scene2),
        "B1": (g2, scene2),          # starts like A2, not like its index partner A1
        "B2": (g3, -scene1),         # starts like nothing
    }
    pairs = [dict(id="b1", label="b1", a="A1", b="B1"), dict(id="b2", label="b2", a="A2", b="B2")]
    out = match_starts(pairs, first_fp=fps_by_spec.get, log=None)
    assert out[0]["a"] == "A2" and "skip" not in out[0] and out[0]["start_dist"] < 1.0
    assert "skip" in out[1]
