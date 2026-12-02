"""Fast CPU unit tests for grounded optional VLM explanation v2 (`rollout_diff/explain.py`)."""
import json
import numpy as np

from rollout_diff.explain import (
    _default_ollama_url,
    build_explain_panels,
    build_explain_prompt,
    explain_diff,
    parse_vlm_response,
)
from rollout_diff.report import write_html


def _sample_run():
    fa = np.full((30, 64, 96, 3), 90, np.uint8)
    fb = np.full((24, 64, 96, 3), 90, np.uint8)
    fa[15:, 20:40, 55:75] = (40, 200, 240)  # cyan cube placed in A
    fb[:12, 20:40, 10:30] = (40, 210, 60)   # green cube knocked off in B
    path = [(min(i, 29), min(i, 23)) for i in range(24)]
    shown = [
        dict(kind="OBJECT DIFF", text="object 1 was not placed here in B (placed in A)",
             box=[0.55, 0.30, 0.78, 0.62], step=23, end_step=23, peak_step=23, score=0.72, info=False),
        dict(kind="MORE TIME", text="+2.0 s at A 1.0-1.5 s (B 0.8-2.0 s)",
             a=[10, 15], b=[8, 20], step=10, frames=20, seconds=2.0, info=False),
    ]
    res = dict(
        path=path, hunks=[], items=[], trim_a=(0, 30), trim_b=(0, 24),
        len_a=30, len_b=24, fps=10, fp="global", alike=0.22, cost=[0.05] * 24,
        spatial=dict(curve=np.full(24, 0.3, np.float32), heat=np.zeros((24, 16, 16), np.uint8),
                     end_score=0.72, end_thr=0.44, mid_thr=0.52, setup_score=0.05,
                     items=[shown[0]], peaks=[]),
        spatial_items=[shown[0]], start_scene_score=0.05, start_scene_warning=None,
    )
    return res, fa, fb, shown


def test_build_explain_panels_v2_overview_burst_and_zoomed_crop():
    res, fa, fb, shown = _sample_run()
    panels, captions, boxed = build_explain_panels(res, fa, fb, shown, max_panels=5, width=160)
    # 1 overview + 1 B-only 6-frame anomaly burst + 1 zoomed crop for Box #1 = 3 images
    assert len(panels) == 3 and len(captions) == 3 and len(boxed) == 1
    assert "OVERVIEW" in captions[0]
    assert "RUN B ONLY" in captions[1]
    assert "ZOOMED CROP #1" in captions[2]
    prompt = build_explain_prompt(res, shown, captions, boxed)
    # Anti-parrot check: prompt must NOT hand the VLM generic "object 1 was not placed" text to copy!
    assert "object 1 was not placed" not in prompt
    assert "ZOOMED CROP #1" in prompt and "b_sequence" in prompt and "seen_in_a" in prompt


def test_default_ollama_url_respects_ollama_host(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11436")
    assert _default_ollama_url() == "http://127.0.0.1:11436/v1"
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11438/")
    assert _default_ollama_url() == "http://localhost:11438/v1"


def test_parse_vlm_response_v2_schema_and_fallback():
    raw_json = """```json
    {
      "start_comparison": "Run A starts with a cyan cube; Run B starts with a green cube.",
      "b_sequence": "At 1.2s the gripper pushes the green cube off the turntable; by 2.3s the basket is empty.",
      "object_diffs": [{"box_id": 1, "object": "cyan cube", "seen_in_a": "cyan cube in black basket", "seen_in_b": "empty black basket", "what_happened": "Placed in A, missing in B."}],
      "outcome_match": "different",
      "root_cause": "Gripper knocked the green cube off the turntable edge in B.",
      "headline": "Run B knocked the green cube off the turntable, leaving the basket empty.",
      "observations": ["Zoomed crop #1 clearly shows the cyan cube in A vs empty basket in B."]
    }
    ```"""
    parsed = parse_vlm_response(raw_json)
    assert parsed["outcome_match"] == "different"
    assert "green cube" in parsed["headline"]
    assert len(parsed["object_diffs"]) == 1 and parsed["object_diffs"][0]["seen_in_b"] == "empty black basket"
    assert any("Run B sequence:" in o for o in parsed["observations"])

    plain = parse_vlm_response("The two runs look identical.\n- Both placed the mug cleanly.")
    assert plain["outcome_match"] == "uncertain"
    assert "identical" in plain["headline"]


def test_explain_diff_v2_openai_backend_and_html_card(monkeypatch, tmp_path):
    import rollout_diff.explain as exp_mod

    res, fa, fb, shown = _sample_run()
    captured = {}

    def fake_openai(panels, prompt, model, base_url, api_key=None, max_tokens=700, timeout=180):
        captured.update(n_panels=len(panels), model=model, url=base_url)
        return json.dumps(dict(
            start_comparison="A has cyan cube, B has green cube.",
            b_sequence="Gripper bumps green cube off left edge at 1.2s.",
            object_diffs=[dict(box_id=1, object="cyan cube", seen_in_a="cyan cube in basket", seen_in_b="empty basket", what_happened="Placed in A, missing in B.")],
            outcome_match="different",
            root_cause="Gripper knocked the green cube off the edge mid-run.",
            headline="Green cube fell off the turntable in B; basket ended empty.",
            observations=["Zoomed crop #1 shows an empty basket in B."],
        ))

    monkeypatch.setattr(exp_mod, "_call_openai_compat", fake_openai)
    out = explain_diff(
        res, fa, fb, shown, backend="openai", url="http://127.0.0.1:11436/v1", model="qwen2.5vl:7b",
        debug_dir=tmp_path / "dbg",
    )
    assert captured["n_panels"] == 3 and captured["model"] == "qwen2.5vl:7b"
    assert (tmp_path / "dbg" / "panel_1.jpg").exists() and (tmp_path / "dbg" / "panel_2.jpg").exists()
    assert (tmp_path / "dbg" / "panel_3.jpg").exists()

    res["explanation"] = out
    hp = tmp_path / "explained.html"
    write_html(res, fa, fb, str(hp), "a.mp4", "b.mp4")
    html_txt = hp.read_text(encoding="utf-8")
    assert "VLM Explanation" in html_txt and "Green cube fell off the turntable" in html_txt
