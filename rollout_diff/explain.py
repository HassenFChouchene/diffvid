"""Optional grounded VLM explanation layer (`--explain`, 100% Apache-2.0 compatible).

Pure-vision `rollout-diff` stays strictly in charge of DTW time sync, robot masking, spatial/object
diffing, and exact timestamps. When `--explain` is enabled, this module acts as a visual microscope
and temporal locator for a local open-weight VLM (Ollama / vLLM / Hugging Face Qwen2.5-VL):

  1. Image 1 — Clean Start & End Overview (`A Start | B Start` over `A End | B End`, zero clutter).
  2. Image 2 — B-Only 6-Frame Anomaly Filmstrip (`B 0.0s`, 4 dense frames right across rollout-diff's
     flagged mid-run divergence / slowdown window, and `B end`) — keeping B visually isolated from A
     so small 7B VLMs never blend A's success into B's failure and actually see drops/knocks unfold.
  3. Images 3+ — 2x Zoomed Side-by-Side Diff Crops (`A end crop | B end crop`) for each detected
     `OBJECT DIFF` / `END DIFF` box, with ZERO generic `"object 1"` text hints so the VLM must
     actually inspect the pixels to name every object and compare A vs B.
"""
import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

DEFAULT_HF_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_OLLAMA_MODEL = "qwen2.5vl:7b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1"


def _default_ollama_url():
    """Respect `OLLAMA_HOST` env var (e.g. `127.0.0.1:11436` or `http://127.0.0.1:11436`)."""
    host = (os.environ.get("OLLAMA_HOST") or "").strip()
    if not host:
        return DEFAULT_OLLAMA_URL
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/") + "/v1"


def _urlopen(req, timeout=180):
    """Open HTTP request, bypassing system proxies for loopback (127.0.0.1 / localhost)."""
    url = req.full_url if hasattr(req, "full_url") else str(req)
    if any(h in url for h in ("127.0.0.1", "localhost", "[::1]")):
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


# ------------------------------------------------------------------ 1. Visual Microscope + B-Burst Builder
def _draw_banner(img_bgr, text, bg=(22, 26, 34), fg=(240, 244, 248), scale=0.50):
    h_bar = 28
    bar = np.full((h_bar, img_bgr.shape[1], 3), bg, dtype=np.uint8)
    safe = text.replace("\u2192", "->").replace("\u00b7", "|").replace("\u2014", "-")
    cv2.putText(bar, safe[:120], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)
    return np.vstack([bar, img_bgr])


def _label_corner(img_bgr, text, fg=(255, 255, 255), bg=(18, 22, 28)):
    out = img_bgr.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.rectangle(out, (4, 4), (tw + 14, th + 12), bg, -1)
    cv2.putText(out, text, (9, th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, fg, 1, cv2.LINE_AA)
    return out


def _build_overview_image(fa, fb, fps, width=384):
    """Image 1: Clean 2x2 overview — top row START (A | B), bottom row END (A | B)."""
    ha, wa = fa[0].shape[:2]
    pw = int(width)
    ph = max(64, int(round(ha * pw / max(wa, 1))))

    def _tile(im_rgb, lbl, fg):
        bgr = cv2.resize(cv2.cvtColor(im_rgb, cv2.COLOR_RGB2BGR), (pw, ph), interpolation=cv2.INTER_AREA)
        return _label_corner(bgr, lbl, fg=fg)

    vgap = np.full((ph, 4, 3), (50, 58, 70), dtype=np.uint8)
    row_st = np.hstack([
        _tile(fa[0], "A START (0.0s)", (120, 235, 140)),
        vgap,
        _tile(fb[0], "B START (0.0s)", (110, 195, 255)),
    ])
    row_en = np.hstack([
        _tile(fa[-1], f"A END ({(len(fa) - 1) / fps:.1f}s)", (120, 235, 140)),
        vgap,
        _tile(fb[-1], f"B END ({(len(fb) - 1) / fps:.1f}s)", (110, 195, 255)),
    ])
    hgap = np.full((4, row_st.shape[1], 3), (50, 58, 70), dtype=np.uint8)
    grid = np.vstack([row_st, hgap, row_en])
    panel = _draw_banner(grid, "IMAGE 1: OVERVIEW — TOP: START (A left | B right)  |  BOTTOM: END (A left | B right)")
    return cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)


def _pick_b_burst_frames(res, fb, shown):
    """Select 6 chronological frame indices of ONLY Video B densely covering the flagged anomaly window."""
    n_b = len(fb)
    if n_b <= 6:
        return list(range(n_b))
    sb, eb = res.get("trim_b", (0, n_b))
    sb = max(0, min(n_b - 1, int(sb)))
    eb = max(sb + 1, min(n_b, int(eb)))
    path = res.get("path") or []

    # Find the highest-priority mid-run anomaly window in B (MID-RUN DIFF / ARM DIFF / largest MORE TIME / SKIPPED)
    win = None
    best_prio = -1.0
    for it in (shown or []):
        if it.get("info"):
            continue
        k = it.get("kind")
        b_span = it.get("b")
        if not b_span or len(b_span) != 2:
            if path and it.get("step") is not None:
                s0 = max(0, min(len(path) - 1, int(it["step"])))
                s1 = max(s0, min(len(path) - 1, int(it.get("end_step", s0))))
                b_span = [path[s0][1], path[s1][1]]
            else:
                continue
        b0 = max(0, min(n_b - 1, int(b_span[0]) + sb))
        b1 = max(b0, min(n_b - 1, int(b_span[1]) + sb))
        if k in ("MID-RUN DIFF", "ARM DIFF"):
            prio = 3.0 + float(it.get("score", 0.5))
        elif k == "MORE TIME" and float(it.get("seconds", 0.0)) >= 1.5:
            prio = 2.0 + min(2.0, float(it.get("seconds", 0.0)) / 3.0)
        elif k == "SKIPPED":
            prio = 1.5 + min(1.5, float(it.get("seconds", 0.0)) / 3.0)
        elif k in ("OBJECT DIFF", "END DIFF") and b0 < n_b - max(5, n_b // 8):
            # Onset of end-state diff mid-run
            b1 = min(n_b - 1, b0 + max(10, (eb - sb) // 4))
            b0 = max(0, b0 - max(10, (eb - sb) // 6))
            prio = 1.0
        else:
            continue
        if prio > best_prio:
            best_prio = prio
            win = (b0, b1)

    if win is not None:
        w0, w1 = win
        # Pad slightly so we see just before and just after the anomaly
        pad = max(4, int(0.06 * (eb - sb)))
        w0 = max(1, w0 - pad)
        w1 = min(n_b - 2, max(w0 + 6, w1 + pad))
        mid4 = np.linspace(w0, w1, 4).round().astype(int).tolist()
        idxs = [0] + mid4 + [n_b - 1]
    else:
        idxs = np.linspace(0, n_b - 1, 6).round().astype(int).tolist()

    # Ensure strictly non-decreasing unique indices when possible
    out = []
    for k in idxs:
        k = max(0, min(n_b - 1, int(k)))
        if out and k <= out[-1] and out[-1] < n_b - 1:
            k = min(n_b - 1, out[-1] + 1)
        out.append(k)
    return out


def _build_b_burst_strip(res, fb, shown, fps, width=320):
    """Image 2: B-ONLY 3x2 chronological filmstrip (6 frames) densely covering the flagged anomaly window."""
    idxs = _pick_b_burst_frames(res, fb, shown)
    hb, wb = fb[0].shape[:2]
    pw = int(width)
    ph = max(64, int(round(hb * pw / max(wb, 1))))
    tiles = []
    for pos, k in enumerate(idxs, start=1):
        bgr = cv2.resize(cv2.cvtColor(fb[k], cv2.COLOR_RGB2BGR), (pw, ph), interpolation=cv2.INTER_AREA)
        tiles.append(_label_corner(bgr, f"[{pos}] B t={k / fps:.1f}s", fg=(0, 230, 255)))
    while len(tiles) < 6:
        tiles.append(np.zeros((ph, pw, 3), dtype=np.uint8))
    vgap = np.full((ph, 4, 3), (50, 58, 70), dtype=np.uint8)
    r1 = np.hstack([tiles[0], vgap, tiles[1], vgap, tiles[2]])
    r2 = np.hstack([tiles[3], vgap, tiles[4], vgap, tiles[5]])
    hgap = np.full((4, r1.shape[1], 3), (50, 58, 70), dtype=np.uint8)
    grid = np.vstack([r1, hgap, r2])
    ts_str = " -> ".join(f"{k / fps:.1f}s" for k in idxs)
    panel = _draw_banner(grid, f"IMAGE 2: RUN B ONLY — CHRONOLOGICAL SEQUENCE ({ts_str})")
    return cv2.cvtColor(panel, cv2.COLOR_BGR2RGB), [round(k / fps, 1) for k in idxs]


def _build_zoomed_crop_pair(fa_end, fb_end, box, idx, crop_size=300):
    """Zoomed 2x side-by-side crop (`A END | B END`) centered on a detected diff box (with 55% context)."""
    h, w = fa_end.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = max(0.08, x1 - x0), max(0.08, y1 - y0)
    mx, my = max(0.06, 0.55 * bw), max(0.06, 0.55 * bh)
    cx0, cy0 = max(0.0, x0 - mx), max(0.0, y0 - my)
    cx1, cy1 = min(1.0, x1 + mx), min(1.0, y1 + my)
    px0, py0 = int(round(cx0 * w)), int(round(cy0 * h))
    px1, py1 = max(px0 + 8, int(round(cx1 * w))), max(py0 + 8, int(round(cy1 * h)))

    def _crop(im_rgb, lbl, fg):
        sub = im_rgb[py0:py1, px0:px1]
        bgr = cv2.resize(cv2.cvtColor(sub, cv2.COLOR_RGB2BGR), (crop_size, crop_size), interpolation=cv2.INTER_CUBIC)
        # Draw subtle guide rectangle showing the exact inner diff box inside the padded crop
        ix0 = int(round((x0 - cx0) / max(cx1 - cx0, 1e-5) * crop_size))
        iy0 = int(round((y0 - cy0) / max(cy1 - cy0, 1e-5) * crop_size))
        ix1 = int(round((x1 - cx0) / max(cx1 - cx0, 1e-5) * crop_size))
        iy1 = int(round((y1 - cy0) / max(cy1 - cy0, 1e-5) * crop_size))
        cv2.rectangle(bgr, (ix0, iy0), (ix1, iy1), (0, 220, 220), 2)
        return _label_corner(bgr, lbl, fg=fg)

    gap = np.full((crop_size, 4, 3), (50, 58, 70), dtype=np.uint8)
    row = np.hstack([
        _crop(fa_end, f"A END - Region #{idx}", (120, 235, 140)),
        gap,
        _crop(fb_end, f"B END - Region #{idx}", (110, 195, 255)),
    ])
    panel = _draw_banner(row, f"ZOOMED CROP #{idx}: END OF A (LEFT) vs END OF B (RIGHT)", scale=0.44)
    return cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)


def build_explain_panels(res, fa, fb, shown, max_panels=5, width=384):
    """Build visual-first VLM input images:
      - Image 1: Clean 2x2 Start & End Overview (A left | B right)
      - Image 2: B-Only 6-Frame Anomaly Filmstrip (isolates B over the exact flagged window!)
      - Images 3..N: 2x Zoomed Side-by-Side Crops (`A end | B end`) for up to `max_panels - 2` diff boxes.

    Returns `(panels_rgb, panel_captions, boxed_items)`.
    """
    fps = float(res.get("fps", 10))
    boxed_items = [
        it for it in (shown or [])
        if it.get("kind") in ("OBJECT DIFF", "END DIFF", "MISSING OUTCOME", "EXTRA CHANGE", "WRONG PLACE", "OBJECT LOST")
        and it.get("box") and not it.get("info")
    ]

    panels, captions = [], []
    # Image 1: Clean Start & End Overview
    panels.append(_build_overview_image(fa, fb, fps, width=width))
    captions.append(
        f"IMAGE 1: OVERVIEW — Top: START (A 0.0s | B 0.0s); "
        f"Bottom: END (A {(len(fa) - 1) / fps:.1f}s | B {(len(fb) - 1) / fps:.1f}s)"
    )

    # Image 2: B-Only 6-Frame Chronological Anomaly Filmstrip
    burst_img, burst_ts = _build_b_burst_strip(res, fb, shown, fps, width=min(320, width))
    panels.append(burst_img)
    captions.append(
        "IMAGE 2: RUN B ONLY — 6 chronological frames (" + " -> ".join(f"[{i+1}] {t:.1f}s" for i, t in enumerate(burst_ts)) + ")"
    )

    # Images 3+: Zoomed A|B End Crops for each detected diff region (zero text-label hints!)
    max_crops = max(1, int(max_panels) - 2)
    for idx, it in enumerate(boxed_items[:max_crops], start=1):
        panels.append(_build_zoomed_crop_pair(fa[-1], fb[-1], it["box"], idx))
        captions.append(f"IMAGE {len(panels)}: ZOOMED CROP #{idx} — End of A (LEFT) vs End of B (RIGHT) at box {it['box']}")

    return panels, captions, boxed_items[:max_crops]


def _encode_jpeg_b64(img_rgb, quality=90):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode keyframe panel as JPEG")
    return base64.b64encode(buf).decode("ascii")


# ------------------------------------------------------------------ 2. Visual-First Anti-Parrot Prompt & Parser
def build_explain_prompt(res, shown, captions, boxed_items):
    """Build a visual-first prompt that forces the VLM to read the zoomed crops and B-only filmstrip
    WITHOUT handing it generic `"object 1"` text phrases to parrot."""
    fps = float(res.get("fps", 10))
    (sa, ea), (sb, eb) = res.get("trim_a", (0, res.get("len_a", 0))), res.get("trim_b", (0, res.get("len_b", 0)))
    act_a, act_b = (ea - sa) / fps, (eb - sb) / fps

    lines = [
        "You are a careful robotics visual inspector. Look ONLY at the images provided — never guess or assume success.",
        "",
        "Images provided:",
        *[f"- {c}" for c in captions],
        "",
        "Objective timing measurements from video sync:",
        f"- Active duration: Run A = {act_a:.1f} s, Run B = {act_b:.1f} s (delta {act_b - act_a:+.1f} s).",
    ]
    # Share ONLY objective timing/setup measurements (NO generic 'object 1 was not placed' text that small VLMs parrot!)
    for it in (shown or []):
        k = it.get("kind")
        if k in ("SETUP DIFF", "ENDS EARLY", "SKIPPED", "MORE TIME"):
            lines.append(f"- [{k}] {it['text']}")
    if boxed_items:
        lines.append(
            f"- Visual diff detected {len(boxed_items)} region(s) where the END of Run B visibly differs from "
            "the END of Run A (shown in ZOOMED CROP #1..N with a cyan guide box)."
        )
    else:
        lines.append("- Pure-vision end-state detector flagged 0 boxed end-state regions (still check IMAGE 1 carefully for container/sorting/count differences!).")

    lines.extend([
        "",
        "Follow these steps IN ORDER using ONLY what you visually see:",
        "Step 1 (START CHECK — IMAGE 1 top): Name the exact object(s) & colors visible at START in A vs B. Do A and B start with the same or different objects?",
        "Step 2 (B ACTION SEQUENCE — IMAGE 2, Run B ONLY): Trace frames [1] -> [2] -> [3] -> [4] -> [5] -> [6] of Run B carefully. "
        "Describe step by step what the robot gripper actually does to the object(s) in Run B: did it grasp cleanly, miss/knock/drop an object off a platform/out of view, leave items unpicked, or put items in the wrong bin?",
        "Step 3 (ZOOMED END CROPS — IMAGES 3+): For EACH Zoomed Crop #k, state literally what exact item & color is inside the cyan box in A (LEFT) vs what is inside B (RIGHT) — e.g. 'blue cube inside black basket' vs 'empty black basket', or 'empty table' vs 'two green plates and green whisk'. NEVER write generic words like 'object 1' or 'an object'!",
        "Step 4 (END OVERVIEW CHECK — IMAGE 1 bottom): Count and compare what ended up in each container/zone in A (bottom-left) vs B (bottom-right).",
        "Step 5 (CONCLUSION): Only AFTER completing Steps 1-4, summarize the true root cause and headline.",
        "",
        "Return ONLY valid JSON with this exact schema (no markdown fences):",
        "{",
        '  "start_comparison": "Exact objects/colors seen at START in A vs B.",',
        '  "b_sequence": "Step-by-step trace of what physically happened across IMAGE 2 frames [1]->[6] in Run B (citing exact timestamps t=...s).",',
        '  "object_diffs": [',
        '    {"box_id": 1, "object": "exact object name & color (NEVER \'object 1\')", "seen_in_a": "what is inside A crop", "seen_in_b": "what is inside B crop", "what_happened": "clear A vs B comparison"}',
        "  ],",
        '  "outcome_match": "same | different | uncertain",',
        '  "root_cause": "Concrete physical cause visible in IMAGE 2 / IMAGE 1 (or \'None\' if outcome matches).",',
        '  "headline": "One sharp sentence naming the exact objects and what went wrong in Run B.",',
        '  "observations": ["2-4 concise factual observations with timestamps"]',
        "}",
    ])
    return "\n".join(lines)


def parse_vlm_response(raw_text):
    """Parse structured JSON from a VLM reply, gracefully handling code fences or plain-text fallback."""
    txt = str(raw_text or "").strip()
    if not txt:
        return dict(headline="No explanation returned by model.", outcome_match="uncertain",
                    root_cause="", start_comparison="", b_sequence="", object_diffs=[], observations=[], raw="")
    cleaned = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    m = re.search(r"\{.*\}", cleaned, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                om = str(obj.get("outcome_match", "uncertain")).strip().lower()
                if om not in ("same", "different", "uncertain"):
                    om = "uncertain"
                diffs = obj.get("object_diffs") if isinstance(obj.get("object_diffs"), list) else []
                obs = obj.get("observations") if isinstance(obj.get("observations"), list) else []
                b_seq = str(obj.get("b_sequence") or "").strip()
                st_cmp = str(obj.get("start_comparison") or "").strip()
                clean_obs = [str(o).strip() for o in obs if str(o).strip()]
                if b_seq and not any(b_seq[:30].lower() in o.lower() for o in clean_obs):
                    clean_obs.insert(0, f"Run B sequence: {b_seq}")
                if st_cmp and not any(st_cmp[:30].lower() in o.lower() for o in clean_obs):
                    clean_obs.insert(0, f"Start setup: {st_cmp}")
                clean_diffs = []
                for d in diffs:
                    if not isinstance(d, dict):
                        continue
                    what = str(d.get("what_happened") or "").strip()
                    sa_txt, sb_txt = str(d.get("seen_in_a") or "").strip(), str(d.get("seen_in_b") or "").strip()
                    if not what and (sa_txt or sb_txt):
                        what = f"A: {sa_txt} | B: {sb_txt}"
                    if d.get("object") or what:
                        clean_diffs.append(dict(
                            box_id=d.get("box_id"),
                            object=str(d.get("object") or "").strip(),
                            seen_in_a=sa_txt,
                            seen_in_b=sb_txt,
                            what_happened=what,
                        ))
                return dict(
                    headline=str(obj.get("headline") or "").strip() or cleaned[:200],
                    outcome_match=om,
                    root_cause=str(obj.get("root_cause") or "").strip(),
                    start_comparison=st_cmp,
                    b_sequence=b_seq,
                    object_diffs=clean_diffs,
                    observations=clean_obs,
                    raw=txt,
                )
        except Exception:
            pass
    first_line = next((ln.strip("-* \t") for ln in cleaned.splitlines() if ln.strip()), cleaned[:200])
    return dict(
        headline=first_line,
        outcome_match="uncertain",
        root_cause="",
        start_comparison="",
        b_sequence="",
        object_diffs=[],
        observations=[ln.strip("-* \t") for ln in cleaned.splitlines()[1:] if ln.strip()][:5],
        raw=txt,
    )


# ------------------------------------------------------------------ 3. Backends (OpenAI-compat HTTP + HF local)
def _probe_openai_endpoint(base_url, timeout=1.5):
    """Quick non-blocking check to see if a local Ollama/vLLM server is already listening."""
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, method="GET")
    try:
        with _urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _call_openai_compat(panels_rgb, prompt, model, base_url, api_key=None, max_tokens=700, timeout=180):
    """Call any OpenAI-compatible vision chat endpoint (Ollama, vLLM, LM Studio, llama.cpp, OpenAI)."""
    content = []
    for im in panels_rgb:
        b64 = _encode_jpeg_b64(im)
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    content.append({"type": "text", "text": prompt})

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.1,
        "max_tokens": int(max_tokens),
    }
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("ROLLOUT_DIFF_VLM_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    elif "127.0.0.1" in base_url or "localhost" in base_url:
        headers["Authorization"] = "Bearer ollama"

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with _urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"VLM endpoint {url} returned HTTP {exc.code}: {body}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not connect to VLM endpoint {url} ({exc.reason}). "
            "Start Ollama (`ollama serve` + `ollama pull qwen2.5vl:7b`) or pass `--explain-backend hf`."
        ) from None
    return data["choices"][0]["message"]["content"]


_HF_CACHE = {}


def _load_hf_vlm(model_id, load_4bit=False):
    """Load & cache a local Hugging Face VLM (e.g. Qwen/Qwen2.5-VL-7B-Instruct, Apache-2.0)."""
    key = (model_id, bool(load_4bit))
    if key in _HF_CACHE:
        return _HF_CACHE[key]
    try:
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as _VLMCls
        except ImportError:
            from transformers import Qwen2_5_VLForConditionalGeneration as _VLMCls
    except ImportError as exc:
        raise RuntimeError(
            "Local HF VLM requires transformers>=4.49 and torch. "
            "Install with: pip install -U 'transformers>=4.49' accelerate qwen-vl-utils"
        ) from exc

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else (torch.float16 if use_cuda else torch.float32)
    kwargs = dict(device_map="auto" if use_cuda else None, dtype=dtype)
    if load_4bit:
        try:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4",
            )
        except ImportError as exc:
            raise RuntimeError("4-bit mode (--explain-4bit) requires bitsandbytes: pip install bitsandbytes") from exc

    processor = AutoProcessor.from_pretrained(model_id)
    model = _VLMCls.from_pretrained(model_id, **kwargs).eval()
    _HF_CACHE[key] = (processor, model)
    return processor, model


def _call_hf_local(panels_rgb, prompt, model_id, load_4bit=False, max_tokens=700):
    """Run local Hugging Face VLM directly in PyTorch on GPU/CPU (zero server needed)."""
    import torch
    from PIL import Image

    processor, model = _load_hf_vlm(model_id, load_4bit=load_4bit)
    pil_images = [Image.fromarray(im) for im in panels_rgb]
    messages = [{
        "role": "user",
        "content": [{"type": "image", "image": im} for im in pil_images] + [{"type": "text", "text": prompt}],
    }]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text_prompt], images=pil_images, padding=True, return_tensors="pt")
    dev = next(model.parameters()).device
    inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=int(max_tokens), do_sample=False)
    in_len = inputs["input_ids"].shape[1]
    trimmed = gen_ids[:, in_len:]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


# ------------------------------------------------------------------ 4. Public entry point
def explain_diff(res, fa, fb, shown, *, backend="auto", model=None, url=None, api_key=None,
                 load_4bit=False, max_panels=5, max_tokens=700, debug_dir=None, log=None):
    """Generate a grounded VLM explanation using overview + B-only anomaly burst + zoomed diff crops."""
    _log = log or (lambda _m: None)
    panels, captions, boxed_items = build_explain_panels(res, fa, fb, shown, max_panels=max_panels)
    prompt = build_explain_prompt(res, shown, captions, boxed_items)

    if debug_dir:
        dd = Path(debug_dir)
        dd.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(panels, start=1):
            cv2.imwrite(str(dd / f"panel_{i}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        (dd / "prompt.txt").write_text(prompt, encoding="utf-8")

    chosen_backend = backend
    chosen_url = url or os.environ.get("ROLLOUT_DIFF_VLM_URL")
    ollama_url = _default_ollama_url()
    if chosen_backend == "auto":
        if chosen_url:
            chosen_backend = "openai"
        elif _probe_openai_endpoint(ollama_url):
            chosen_backend = "openai"
            chosen_url = ollama_url
        else:
            chosen_backend = "hf"

    if chosen_backend == "openai":
        chosen_url = chosen_url or ollama_url
        chosen_model = model or os.environ.get("ROLLOUT_DIFF_VLM_MODEL") or DEFAULT_OLLAMA_MODEL
        _log(f"Stage: generating VLM explanation via {chosen_url} ({chosen_model}, {len(panels)} focused image(s)) ...")
        raw = _call_openai_compat(panels, prompt, model=chosen_model, base_url=chosen_url,
                                  api_key=api_key, max_tokens=max_tokens)
    elif chosen_backend == "hf":
        chosen_model = model or os.environ.get("ROLLOUT_DIFF_VLM_MODEL") or DEFAULT_HF_MODEL
        q_note = ", 4-bit" if load_4bit else ""
        _log(f"Stage: generating VLM explanation locally via HF ({chosen_model}{q_note}, {len(panels)} focused image(s)) ...")
        raw = _call_hf_local(panels, prompt, model_id=chosen_model, load_4bit=load_4bit, max_tokens=max_tokens)
    else:
        raise ValueError(f"Unknown explain backend '{backend}' (expected 'auto', 'openai', or 'hf')")

    if debug_dir:
        (Path(debug_dir) / "answer.txt").write_text(str(raw), encoding="utf-8")
    parsed = parse_vlm_response(raw)
    parsed["model"] = chosen_model
    parsed["backend"] = chosen_backend
    parsed["panels"] = captions
    _log(f"  VLM explanation ready (outcome: {parsed['outcome_match']})")
    return parsed
