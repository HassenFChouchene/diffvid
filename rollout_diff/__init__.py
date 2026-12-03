"""rollout-diff: A git diff for robot runs.

Quick 3-line Python API:
    import rollout_diff as rd
    d = rd.diff("good.mp4", "new.mp4", world_diff=True)
    d.save_html("report.html")   # or d.save_video("diff.mp4") / d.save_video("diff.gif")
"""
import json as _json
import os as _os
import warnings as _warnings
from pathlib import Path as _Path

_os.environ.setdefault("USE_TF", "0")                         # PyTorch only; ignore broken TensorFlow installs
_os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows non-Developer-Mode warning spam
_os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")   # keep CLI output calm; set to 0 to re-enable
_warnings.filterwarnings("ignore", message=r"Failed to find CUDA\.", category=UserWarning)
_warnings.filterwarnings("ignore", message=r"xFormers is not available.*", category=UserWarning)

__version__ = "1.0.1"


class DiffResult:
    """User-friendly result object returned by `rollout_diff.diff(...)`."""

    def __init__(self, raw, fa, fb, name_a, name_b, shown, verdict, badge, note="", min_s=1.0, gated=False):
        self.raw = raw
        self.fa = fa
        self.fb = fb
        self.name_a = str(name_a)
        self.name_b = str(name_b)
        self.items = shown
        self.verdict = verdict
        self.badge = badge
        self.note = note
        self.min_s = float(min_s)
        self.gated = bool(gated)

        fps = float(raw.get("fps", 10))
        (sa, ea), (sb, eb) = raw["trim_a"], raw["trim_b"]
        self.active_a = round((ea - sa) / fps, 2)
        self.active_b = round((eb - sb) / fps, 2)
        self.active_delta_s = round(self.active_b - self.active_a, 2)
        self.start_scene_warning = raw.get("start_scene_warning")
        self.explanation = raw.get("explanation")

        from .report import INFO_KINDS
        self.n_diffs = sum(1 for it in shown if it["kind"] not in INFO_KINDS)

    def __repr__(self):
        return (f"DiffResult({self.badge!r}, n_diffs={self.n_diffs}, "
                f"active={self.active_a:.1f}s->{self.active_b:.1f}s ({self.active_delta_s:+.1f}s))")

    def save_html(self, path):
        """Write the interactive synced HTML report to `path`."""
        from .report import write_html
        p = _Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_html(self.raw, self.fa, self.fb, str(p), self.name_a, self.name_b,
                   min_s=self.min_s, floor_note=self.note, gated=self.gated)
        return p

    def save_video(self, path, width=400, fps=None, speed=1.0, max_frames=220):
        """Write a synced side-by-side diff `.mp4` video or `.gif` animation to `path`."""
        from .export import write_video
        return write_video(self.raw, self.fa, self.fb, path, name_a=self.name_a, name_b=self.name_b,
                           min_s=self.min_s, width=width, fps=fps, speed=speed,
                           max_frames=max_frames, gated=self.gated)

    def to_json(self, path=None):
        """Return a JSON-serializable summary dict (and optionally write it to `path`)."""
        payload = dict(
            a=self.name_a, b=self.name_b, summary=self.badge,
            verdict=self.verdict if self.gated else None,
            fps=self.raw["fps"], fp=self.raw["fp"], alike=self.raw["alike"],
            trim_a=self.raw["trim_a"], trim_b=self.raw["trim_b"],
            active_a=self.active_a, active_b=self.active_b, active_delta_s=self.active_delta_s,
            start_scene_score=self.raw.get("start_scene_score"),
            start_scene_warning=self.start_scene_warning,
            explanation=self.explanation,
            items=self.items,
        )
        if path is not None:
            p = _Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(_json.dumps(payload, indent=1, default=float), encoding="utf-8")
        return payload

    def log_wandb(self, run=None, prefix="rollout_diff", include_html=True):
        """Log diff counts, active-time delta, and (optionally) the interactive HTML report to Weights & Biases."""
        try:
            import wandb
        except ImportError as exc:
            raise ImportError("log_wandb() requires wandb (pip install wandb).") from exc
        import tempfile
        target = run if run is not None else wandb
        metrics = {
            f"{prefix}/n_diffs": self.n_diffs,
            f"{prefix}/active_a_s": self.active_a,
            f"{prefix}/active_b_s": self.active_b,
            f"{prefix}/active_delta_s": self.active_delta_s,
            f"{prefix}/passed": int(self.verdict == "PASS"),
        }
        if include_html:
            with tempfile.TemporaryDirectory() as td:
                hp = self.save_html(_Path(td) / "report.html")
                metrics[f"{prefix}/report"] = wandb.Html(hp.read_text(encoding="utf-8"))
        target.log(metrics)
        return metrics


def diff(a, b, *, cam="side", fps=10, fp="global", world_diff=False, channels=False,
         track=False, arm_diff=False, explain=False, explain_model=None, explain_backend="auto",
         explain_url=None, explain_4bit=False, also=None, min_s=1.0, gated=False, robot=None):
    """Compare two robot runs (`.mp4` files or local/HF Hub `dataset#episode`) in one Python call.

    Returns a `DiffResult` with `.items`, `.badge`, `.active_delta_s`, `.save_html(...)`,
    `.save_video(...)`, `.to_json(...)`, and `.log_wandb(...)`.
    """
    from .core import compare, load_run
    from .report import diff_badge, summary

    fa = a if hasattr(a, "ndim") else load_run(a, fps=fps, cam=cam)
    fb = b if hasattr(b, "ndim") else load_run(b, fps=fps, cam=cam)
    name_a = "run_a" if hasattr(a, "ndim") else str(a)
    name_b = "run_b" if hasattr(b, "ndim") else str(b)
    goods = [(g if hasattr(g, "ndim") else load_run(g, fps=fps, cam=cam)) for g in (also or [])]

    note = ""
    if world_diff:
        from . import world_diff as wd_mod
        res = compare(fa, fb, fps=fps, fp=fp, spatial=False)
        res["spatial"] = wd_mod.spot_world(fa, fb, res, goods=goods, mask_model=robot)
        res["spatial_items"] = res["spatial"]["items"]
        note = "robot-free world-change diff (SAM 2.1 + DINOv2-reg, Apache-2.0)"
    else:
        use_ch = bool(channels or track or arm_diff or robot is not None)
        res = compare(fa, fb, fps=fps, fp=fp, spatial=True, robot=robot, channels=use_ch,
                      arm_diff=arm_diff, track=track, spec_a=name_a, spec_b=name_b, goods=goods)
        if use_ch:
            note = "OBJECT DIFF (32x32 plates) + REST DIFF + TIMING" + (" · LocoTrack-S" if track else "")

    shown, verdict = summary(res, min_s=min_s)
    if explain:
        from .explain import explain_diff
        res["explanation"] = explain_diff(
            res, fa, fb, shown, backend=explain_backend, model=explain_model,
            url=explain_url, load_4bit=explain_4bit,
        )
        note = (note + " · " if note else "") + f"VLM ({res['explanation']['model']})"
    badge, _ = diff_badge(shown, gated=gated, verdict=verdict)
    return DiffResult(res, fa, fb, name_a, name_b, shown, verdict, badge, note=note, min_s=min_s, gated=gated)


def batch(a, b, out_dir, *, episodes=None, max_pairs=None, cam="side", fps=10, fp="global",
          world_diff=False, channels=False, track=False, arm_diff=False, also=None,
          min_s=1.0, gated=False, robot=None, log=print):
    """Compare many video pairs or two checkpoints/datasets and write an interactive `index.html` dashboard."""
    from .batch import resolve_batch_pairs, run_batch

    pairs = resolve_batch_pairs(a, b, episodes=episodes, max_pairs=max_pairs)
    use_ch = bool((channels or track or arm_diff or robot is not None) and not world_diff)
    return run_batch(
        pairs, out_dir, name_a=str(a), name_b=str(b), fps=fps, cam=cam, fp=fp,
        world_diff_mode=world_diff, channels=use_ch, arm_diff=arm_diff, track=track,
        robot=robot, also=also, min_s=min_s, gated=gated, log=log,
    )


__all__ = ["__version__", "DiffResult", "diff", "batch"]
