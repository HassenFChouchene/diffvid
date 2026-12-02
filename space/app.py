"""Hugging Face Space (Gradio) web app for rollout-diff.

- Pre-computed examples open instantly with zero GPU usage (loaded from local docs/demo/ or fetched once
  from GitHub raw URL at startup).
- Live uploads are capped at 30 s per video and run with ZeroGPU (@spaces.GPU) when available, or local
  GPU/CPU otherwise.
- Reports are rendered inside a sandboxed <iframe srcdoc=...> so the synced video scrubber JavaScript
  runs natively (Gradio strips <script> tags from raw gr.HTML), plus a Download button for the full file.
"""
import html as html_lib
import os
import tempfile
import urllib.request
from pathlib import Path

import cv2

MAX_VIDEO_SECONDS = 30.0
DEMO_RAW_BASE = "https://raw.githubusercontent.com/HassenFChouchene/diffvid/main/docs/demo"
EXAMPLES = {
    "Cube knocked onto table — NOT PLACED + UNEXPECTED (v1.0.0)": "v1_spin_table.html",
    "Dual-arm groceries: wrong-bin swap — WRONG TARGET ×2 (BotFails, Apache-2.0)": "v1_groceries_wrong_bin.html",
    "Blind ACT piling glasses: tipped cup — NOT PLACED (kantine/piling_glasses)": "teach_check_glasses.html",
    "Cube slides off table out of view — DROPPED (v1.0.0)": "v1_spin_dropped.html",
    "Blind good run — PASS, 0 failures (kantine/piling_glasses)": "v1_glasses_good_pass.html",
}

_DEMO_CACHE = Path(tempfile.gettempdir()) / "rollout_diff_space_demos"


def video_duration_s(path):
    """Return video duration in seconds (0.0 if unreadable)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return float(frames / fps) if fps > 0 else 0.0


def validate_uploads(path_a, path_b, max_seconds=MAX_VIDEO_SECONDS):
    """Return error string if either video is missing, unreadable, or longer than `max_seconds`; else None."""
    if not path_a or not path_b:
        return "Please upload both Run A (reference) and Run B (run to compare)."
    for label, p in (("Run A", path_a), ("Run B", path_b)):
        dur = video_duration_s(p)
        if dur <= 0.0:
            return f"Could not read {label} video file. Please upload a standard .mp4/.mov/.webm clip."
        if dur > max_seconds + 0.5:
            return (f"{label} is {dur:.1f} s long — live web runs are capped at {max_seconds:.0f} s. "
                    "Trim the clip or run locally with `pip install rollout-diff`.")
    return None


def report_iframe(html_text, height=940):
    """Wrap a self-contained rollout-diff HTML report in a sandboxed iframe so its JS player runs in Gradio."""
    escaped = html_lib.escape(html_text, quote=True)
    return (
        f'<iframe srcdoc="{escaped}" sandbox="allow-scripts allow-same-origin" '
        f'style="width:100%;height:{height}px;border:1px solid #d5dce3;border-radius:12px;background:#fff;">'
        "</iframe>"
    )


def load_example_html(example_label):
    """Return (iframe_html, local_file_path) for a pre-computed example (instant, zero GPU)."""
    fname = EXAMPLES[example_label]
    local_demo = Path(__file__).resolve().parent.parent / "docs" / "demo" / fname
    if local_demo.exists():
        p = local_demo
    else:
        _DEMO_CACHE.mkdir(parents=True, exist_ok=True)
        p = _DEMO_CACHE / fname
        if not p.exists():
            urllib.request.urlretrieve(f"{DEMO_RAW_BASE}/{fname}", str(p))
    return report_iframe(p.read_text(encoding="utf-8")), str(p)


try:
    import spaces
    _gpu = spaces.GPU(duration=90)
except ImportError:
    def _gpu(fn):
        return fn


@_gpu
def _run_diff_gpu(path_a, path_b, mode, fps=10):
    from rollout_diff.core import compare, load_run
    from rollout_diff.report import diff_badge, summary, write_html

    fa = load_run(path_a, fps=fps)
    fb = load_run(path_b, fps=fps)
    use_world = mode.startswith("World diff")
    if use_world:
        from rollout_diff import world_diff
        res = compare(fa, fb, fps=fps, spatial=False)
        res["spatial"] = world_diff.spot_world(fa, fb, res)
        res["spatial_items"] = res["spatial"]["items"]
        note = "robot-free world-change diff (SAM 2.1 + Grounding DINO + DINOv2-reg, Apache-2.0)"
    else:
        res = compare(fa, fb, fps=fps, spatial=True)
        note = "fast spatial + timing diff (no robot cut-out)"

    out_dir = Path(tempfile.mkdtemp(prefix="rollout_diff_"))
    out_html = out_dir / "rollout_diff_report.html"
    write_html(res, fa, fb, str(out_html), Path(path_a).name, Path(path_b).name, floor_note=note, gated=False)
    shown, verdict = summary(res)
    badge, _ = diff_badge(shown, gated=False, verdict=verdict)
    lines = [f"**{badge}** — {len(shown)} item(s)"]
    if res.get("start_scene_warning"):
        lines.append(f"> **Warning:** {res['start_scene_warning']}")
    for it in shown:
        lines.append(f"- `{it['kind']}`: {it['text']}")
    return "\n".join(lines), report_iframe(out_html.read_text(encoding="utf-8")), str(out_html)


def run_live(video_a, video_b, mode):
    err = validate_uploads(video_a, video_b)
    if err:
        return f"**Notice:** {err}", "", None
    return _run_diff_gpu(video_a, video_b, mode)


def build_app():
    import gradio as gr

    with gr.Blocks(title="rollout-diff — A git diff for robot runs") as demo:
        gr.Markdown(
            "# rollout-diff — A git diff for robot runs\n"
            "Two fixed-camera videos of the **same robot job in the same start scene** in -> "
            "**where and when** they differ out. No VLM, no training, Apache-2.0.\n\n"
            "[GitHub](https://github.com/HassenFChouchene/diffvid) · `pip install \"rollout-diff[world]\"`"
        )
        with gr.Tabs():
            with gr.Tab("Instant Examples (no GPU wait)"):
                ex_pick = gr.Dropdown(
                    choices=list(EXAMPLES.keys()),
                    value=list(EXAMPLES.keys())[0],
                    label="Choose a pre-computed robot rollout pair",
                )
                ex_dl = gr.DownloadButton("Download standalone HTML report")
                ex_frame = gr.HTML()
                ex_pick.change(load_example_html, inputs=[ex_pick], outputs=[ex_frame, ex_dl])
                demo.load(load_example_html, inputs=[ex_pick], outputs=[ex_frame, ex_dl])

            with gr.Tab("Compare Your Videos (<= 30 s each)"):
                with gr.Row():
                    vid_a = gr.Video(label="Run A (reference run, <= 30 s)")
                    vid_b = gr.Video(label="Run B (new run to compare, <= 30 s)")
                mode = gr.Radio(
                    choices=[
                        "World diff (SAM 2.1 + Grounding DINO, robot cut-out)",
                        "Fast spatial + timing (no robot cut-out)",
                    ],
                    value="World diff (SAM 2.1 + Grounding DINO, robot cut-out)",
                    label="Diff mode",
                )
                run_btn = gr.Button("Compare Runs", variant="primary")
                status_md = gr.Markdown()
                live_dl = gr.DownloadButton("Download standalone HTML report")
                live_frame = gr.HTML()
                run_btn.click(run_live, inputs=[vid_a, vid_b, mode], outputs=[status_md, live_frame, live_dl])
    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
