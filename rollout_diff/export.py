"""Export a synced side-by-side diff video (.mp4) or animated GIF (.gif) with boxes, arrows, and timeline.

Uses OpenCV (`cv2.VideoWriter`) for `.mp4` and Pillow (`PIL.Image`) for `.gif` — zero external ffmpeg
binaries needed, ready to paste straight into GitHub PRs, Slack, Discord, X, or papers.
"""
from pathlib import Path

import cv2
import numpy as np

from .report import COLORS, INFO_KINDS, _steps, diff_badge, summary


def _hex_bgr(hex_str, default=(72, 29, 225)):
    h = str(hex_str or "").lstrip("#")
    if len(h) != 6:
        return default
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def _draw_pill(img, text, x, y, bg_bgr, fg_bgr=(255, 255, 255), scale=0.48, thick=1):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad_x, pad_y = 7, 4
    x = max(2, min(img.shape[1] - tw - 2 * pad_x - 2, x))
    y = max(2, min(img.shape[0] - th - 2 * pad_y - 2, y))
    x1 = min(img.shape[1] - 2, x + tw + 2 * pad_x)
    y1 = min(img.shape[0] - 2, y + th + 2 * pad_y)
    cv2.rectangle(img, (x, y), (x1, y1), bg_bgr, -1)
    cv2.putText(img, text, (x + pad_x, y + pad_y + th - 1), cv2.FONT_HERSHEY_SIMPLEX,
                scale, fg_bgr, thick, cv2.LINE_AA)
    return x1 - x


def _draw_dashed_rect(img, p0, p1, color, thick=2, dash=7, gap=5):
    x0, y0 = p0
    x1, y1 = p1
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        dist = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        if dist < 1:
            continue
        dx, dy = (b[0] - a[0]) / dist, (b[1] - a[1]) / dist
        pos = 0.0
        while pos < dist:
            e = min(dist, pos + dash)
            cv2.line(img, (int(round(a[0] + dx * pos)), int(round(a[1] + dy * pos))),
                     (int(round(a[0] + dx * e)), int(round(a[1] + dy * e))), color, thick, cv2.LINE_AA)
            pos += dash + gap


def _draw_dashed_poly(img, pts, color, thick=2, dash=6, gap=5):
    for i in range(1, len(pts)):
        a, b = pts[i - 1], pts[i]
        dist = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        if dist < 1:
            continue
        dx, dy = (b[0] - a[0]) / dist, (b[1] - a[1]) / dist
        pos = 0.0
        while pos < dist:
            e = min(dist, pos + dash)
            cv2.line(img, (int(round(a[0] + dx * pos)), int(round(a[1] + dy * pos))),
                     (int(round(a[0] + dx * e)), int(round(a[1] + dy * e))), color, thick, cv2.LINE_AA)
            pos += dash + gap


def render_diff_frames(res, fa, fb, name_a="A", name_b="B", min_s=1.0, floor_items=None,
                       obj_items=None, width=400, max_frames=220, gated=False):
    """Render RGB frames of a synced side-by-side diff clip (header + A|B panels + boxes + timeline)."""
    shown, verdict = summary(res, min_s=min_s, floor_items=floor_items, obj_items=obj_items)
    badge_txt, badge_cls = diff_badge(shown, gated=gated, verdict=verdict)
    path = res.get("path") or [(0, 0)]
    fps = float(res.get("fps", 10))
    (sa, ea), (sb, eb) = res.get("trim_a", (0, len(fa))), res.get("trim_b", (0, len(fb)))
    act_a, act_b = (ea - sa) / fps, (eb - sb) / fps
    act_d = act_b - act_a

    # Precompute path step spans for every non-info item
    active_items = []
    for it in shown:
        if it.get("info") or it["kind"] in INFO_KINDS:
            continue
        s0, s1 = _steps(it, path, sa, sb)
        active_items.append(dict(it, _s0=int(s0), _s1=int(s1), _bgr=_hex_bgr(COLORS.get(it["kind"]))))

    # Panel geometry
    h0, w0 = fa[0].shape[:2]
    pw = int(width)
    ph = max(64, int(round(h0 * pw / max(w0, 1))) & ~1)
    hdr_h, bar_h, gap = 36, 36, 4
    total_w = pw * 2 + gap
    total_h = hdr_h + ph + bar_h
    badge_bgr = (61, 128, 21) if badge_cls == "pass" else (38, 38, 220) if badge_cls == "fail" else (12, 88, 234)

    S = len(path)
    stride = max(1, int(np.ceil(S / max(1, int(max_frames)))))
    step_indices = list(range(0, S, stride))
    if step_indices[-1] != S - 1:
        step_indices.append(S - 1)

    frames_out = []
    for s in step_indices:
        ia, jb = path[s]
        fa_i = min(len(fa) - 1, ia + sa)
        fb_i = min(len(fb) - 1, jb + sb)
        img_a = cv2.resize(cv2.cvtColor(fa[fa_i], cv2.COLOR_RGB2BGR), (pw, ph), interpolation=cv2.INTER_AREA)
        img_b = cv2.resize(cv2.cvtColor(fb[fb_i], cv2.COLOR_RGB2BGR), (pw, ph), interpolation=cv2.INTER_AREA)

        # Draw active boxes, trajectories, and timing pills on B
        live_texts = []
        tim_y = 8
        for it in active_items:
            if not (it["_s0"] <= s <= it["_s1"]):
                continue
            live_texts.append(f"{it['kind']}: {it['text']}")
            box = it.get("box")
            if box and len(box) == 4:
                x0, y0, x1, y1 = box
                p0 = (int(x0 * pw), int(y0 * ph))
                p1 = (int(x1 * pw), int(y1 * ph))
                is_missing = ("not placed" in it["text"] or "removed / missing" in it["text"])
                tag = it.get("object_name") or it["kind"]
                pill_y = p0[1] - 18 if p0[1] >= 22 else (p0[1] + 28 if p0[0] < 95 else p0[1] + 4)
                if is_missing:
                    _draw_dashed_rect(img_b, p0, p1, it["_bgr"], thick=2)
                    _draw_pill(img_b, tag, p0[0], pill_y, it["_bgr"], scale=0.38, thick=1)
                else:
                    cv2.rectangle(img_b, p0, p1, it["_bgr"], 2)
                    _draw_pill(img_b, tag, p0[0], pill_y, it["_bgr"], scale=0.38, thick=1)
                tr = it.get("track")
                if tr and len(tr) >= 2:
                    pts = np.array([[int(x * pw), int(y * ph)] for x, y in tr], np.int32)
                    cv2.polylines(img_b, [pts], False, (21, 204, 250), 2, cv2.LINE_AA)
                    cv2.circle(img_b, tuple(pts[0]), 3, (94, 197, 34), -1)
                    cv2.arrowedLine(img_b, tuple(pts[-2]), tuple(pts[-1]), (21, 204, 250), 2, tipLength=0.45)
            elif it["kind"] in ("MORE TIME", "LESS TIME", "SKIPPED", "ENDS EARLY"):
                short_t = it["text"].split(":")[0][:36]
                _draw_pill(img_b, f"{it['kind']} {short_t}", max(8, pw - 235), tim_y, it["_bgr"], scale=0.40, thick=1)
                tim_y += 24

        _draw_pill(img_a, f"A  {fa_i / fps:.1f}s", 8, 8, (42, 23, 15), scale=0.46, thick=1)
        _draw_pill(img_b, f"B  {fb_i / fps:.1f}s", 8, 8, (42, 23, 15), scale=0.46, thick=1)

        canvas = np.full((total_h, total_w, 3), (27, 21, 17), dtype=np.uint8)
        # Header bar
        cv2.putText(canvas, "rollout-diff", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 248), 2, cv2.LINE_AA)
        bw = _draw_pill(canvas, badge_txt, 128, 7, badge_bgr, scale=0.46, thick=1)
        act_str = f"active {act_a:.1f}s -> {act_b:.1f}s ({act_d:+.1f}s)"
        cv2.putText(canvas, act_str, (138 + bw, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (184, 163, 148), 1, cv2.LINE_AA)

        # Panels
        canvas[hdr_h:hdr_h + ph, 0:pw] = img_a
        canvas[hdr_h:hdr_h + ph, pw + gap:total_w] = img_b

        # Timeline bar
        ty0 = hdr_h + ph + 6
        ty1 = ty0 + 10
        tx0, tx1 = 10, total_w - 10
        cv2.rectangle(canvas, (tx0, ty0), (tx1, ty1), (68, 53, 43), -1)
        span_w = max(1, tx1 - tx0)
        denom = max(1, S - 1)
        for it in active_items:
            sx0 = tx0 + int(round(it["_s0"] / denom * span_w))
            sx1 = max(sx0 + 3, tx0 + int(round(it["_s1"] / denom * span_w)))
            cv2.rectangle(canvas, (sx0, ty0), (min(tx1, sx1), ty1), it["_bgr"], -1)
        cx = tx0 + int(round(s / denom * span_w))
        cv2.line(canvas, (cx, ty0 - 2), (cx, ty1 + 2), (255, 255, 255), 2)

        cap = live_texts[0] if live_texts else f"{Path(str(name_a)).name}  vs  {Path(str(name_b)).name}"
        cap = cap.replace("\u2192", "->").replace("\u00b7", "|").replace("\u2014", "-")
        if len(cap) > 95:
            cap = cap[:92] + "..."
        cv2.putText(canvas, cap, (10, total_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (226, 232, 240), 1, cv2.LINE_AA)
        frames_out.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

    eff_fps = max(1.0, (fps / stride))
    return frames_out, eff_fps


def write_video(res, fa, fb, out_path, name_a="A", name_b="B", min_s=1.0, floor_items=None,
                obj_items=None, width=400, fps=None, speed=1.0, max_frames=220, gated=False):
    """Write a shareable synced side-by-side diff `.mp4` video or `.gif` animation."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ext = out_p.suffix.lower()
    cap_frames = min(max_frames, 120) if ext == ".gif" else max_frames
    frames, eff_fps = render_diff_frames(
        res, fa, fb, name_a=name_a, name_b=name_b, min_s=min_s, floor_items=floor_items,
        obj_items=obj_items, width=width, max_frames=cap_frames, gated=gated,
    )
    play_fps = float(fps) if fps else max(2.0, eff_fps * float(speed))

    if ext == ".gif":
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Exporting .gif needs Pillow (pip install pillow) or use .mp4 instead.") from exc
        pil_frames = [Image.fromarray(f).quantize(colors=160, method=Image.Quantize.FASTOCTREE) for f in frames]
        dur_ms = max(40, int(round(1000.0 / play_fps)))
        pil_frames[0].save(
            str(out_p), save_all=True, append_images=pil_frames[1:],
            duration=dur_ms, loop=0, optimize=True,
        )
        return out_p

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_p), fourcc, play_fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"Could not open video writer for {out_p}")
    try:
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    finally:
        vw.release()
    return out_p
