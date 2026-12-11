"""Plain-text summary and a single-file HTML report (frames + spatial diff heatmap embedded, no internet needed)."""
import base64
import html
import json
from pathlib import Path

import cv2

COLORS = {
    "UNUSUAL": "#e11d48",
    "MOST DIFFERENT": "#64748b",
    "MISSING OUTCOME": "#e11d48",
    "EXTRA CHANGE": "#dc2626",
    "WRONG PLACE": "#ea580c",
    "OBJECT LOST": "#d97706",
    "SAME OUTCOME": "#15803d",
    "END DIFF": "#e11d48",
    "MID-RUN DIFF": "#f97316",
    "SETUP DIFF": "#0284c7",
    "MORE TIME": "#d97706",
    "ENDS EARLY": "#dc2626",
    "SKIPPED": "#7c3aed",
    "LESS TIME": "#2563eb",
    "SLOW STEP": "#b91c1c",
    "END DIFFERS": "#be185d",
    "OBJECT": "#0f766e",
    "OBJECT OK": "#15803d",
    "OBJECT DIFF": "#0d9488",
    "ARM DIFF": "#6366f1",
    "INCOMPLETE": "#ea580c",
}
FAILS = {"SLOW STEP", "END DIFFERS", "ENDS EARLY", "SKIPPED", "END DIFF", "OBJECT", "UNUSUAL",
         "MISSING OUTCOME", "EXTRA CHANGE", "WRONG PLACE", "OBJECT LOST", "OBJECT DIFF", "ARM DIFF", "INCOMPLETE"}
INFO_KINDS = {"SETUP DIFF", "OBJECT OK", "MOST DIFFERENT", "SAME OUTCOME"}
SPATIAL_KINDS = ("END DIFF", "MID-RUN DIFF", "SETUP DIFF", "UNUSUAL", "MOST DIFFERENT",
                 "MISSING OUTCOME", "EXTRA CHANGE", "WRONG PLACE", "OBJECT LOST", "SAME OUTCOME", "INCOMPLETE",
                 "OBJECT DIFF", "ARM DIFF")


def summary(res, min_s=1.0, floor_items=None, obj_items=None):
    """One line per detected difference, plus a PASS/FAIL verdict (used in gated --floor/--object/--check modes)."""
    fps, sa, sb = res["fps"], res["trim_a"][0], res["trim_b"][0]
    ta = lambda k: f"{(k + sa) / fps:.1f}"
    tb = lambda k: f"{(k + sb) / fps:.1f}"
    shown = []
    outcome_ok = any(it["kind"] == "OBJECT OK" for it in obj_items or [])
    a_end = res["trim_a"][1] - res["trim_a"][0] - 1
    after = lambda it: outcome_ok and it["kind"] == "MORE TIME" and it["a"][1] >= a_end
    for it in floor_items or []:
        if it["kind"] == "SLOW STEP":
            text = (f"A {it['a'][0] / fps:.1f}-{it['a'][1] / fps:.1f} s took {it['took']:.1f} s in B, "
                    f"normally {it['normal']:.1f} +/- {it['spread']:.2f} s")
        else:
            text = f"B's final view differs from good runs (distance {it['dist']:.2f}, normal up to {it['thr']:.2f})"
        shown.append(dict(it, text=text, untrimmed=True))
    for it in res.get("spatial_items") or []:
        kind = it["kind"]
        if kind == "SETUP DIFF":
            text = it.get("detail") or f"initial scene differs already at t=0 (score {it['score']:.2f}; discounted from execution diff)"
        elif kind == "UNUSUAL":
            a0, a1 = it["a"]
            b0, b1 = it["b"]
            text = it.get("detail") or (f"unusual from B {tb(b0)} s to {tb(b1)} s (A {ta(a0)}-{ta(a1)} s): "
                                        f"{it['score']:.1f}x what normal runs reach there")
        elif kind == "MOST DIFFERENT":
            text = (f"nothing beyond what the normal runs show; closest at B {tb(it['b'][0])} s "
                    f"({it['score']:.1f}x of the normal-run level)")
        elif kind == "END DIFF":
            a0, a1 = it["a"]
            b0, b1 = it["b"]
            text = (f"region differs from B {tb(b0)}-{tb(b1)} s to end "
                    f"(A {ta(a0)}-{ta(a1)} s; score {it['score']:.2f})")
        elif kind in ("MISSING OUTCOME", "EXTRA CHANGE", "WRONG PLACE", "OBJECT LOST", "SAME OUTCOME",
                      "OBJECT DIFF", "ARM DIFF"):
            text = it.get("detail") or f"{kind.lower()} (score {it['score']:.2f})"
        else:
            a0, a1 = it["a"]
            b0, b1 = it["b"]
            text = it.get("detail") or (f"trajectory/region diverges at B {tb(b0)}-{tb(b1)} s "
                                        f"(A {ta(a0)}-{ta(a1)} s; peak {it['score']:.2f})")
        shown.append(dict(it, text=text, seconds=it.get("frames", 0) / fps))
    for it in res["items"]:
        sec = it["frames"] / fps
        if sec < min_s:
            continue
        a0, a1 = it["a"]
        if it["kind"] == "MORE TIME":
            b = f" (B {tb(it['b'][0])}-{tb(it['b'][1])} s)" if it["b"] else ""
            text = (f"+{sec:.1f} s at A {ta(a0)}-{ta(a1)} s{b}: "
                    f"{it['slower'] / fps:.1f} s slower, {it['extra'] / fps:.1f} s extra") + (
                "; B goes on after A's video ends, and the object check passed" if after(it) else "")
        elif it["kind"] == "ENDS EARLY":
            text = f"B ends early: A {ta(a0)}-{ta(a1)} s not done ({sec:.1f} s)" + (
                "; the object check passed, so only motion after the task is missing" if outcome_ok else "")
        elif it["kind"] == "SKIPPED":
            text = f"B skips A {ta(a0)}-{ta(a1)} s ({sec:.1f} s)"
        else:
            text = f"-{sec:.1f} s at A {ta(a0)}-{ta(a1)} s (B faster)"
        shown.append(dict(it, text=text, seconds=sec))
    shown += [dict(it, seconds=0.0) for it in obj_items or []]
    fail = any(not it.get("info") and it["kind"] in FAILS - ({"ENDS EARLY"} if outcome_ok else set()) for it in shown) or \
        any(not it.get("info") and it["kind"] == "MORE TIME" and it["extra"] / fps >= min_s and not after(it) for it in shown)
    return shown, "FAIL" if fail else "PASS"


def diff_badge(shown, gated=False, verdict="PASS"):
    """Header badge label and CSS class: neutral 'N DIFFS' / 'NO DIFF' by default, 'PASS'/'FAIL' when gated."""
    if gated:
        return verdict, verdict.lower()
    n = sum(1 for it in shown if it["kind"] not in INFO_KINDS and not it.get("info"))
    if n == 0:
        return "NO DIFF", "pass"
    return (f"{n} DIFF" if n == 1 else f"{n} DIFFS"), "diff"


def _steps(it, path, sa=0, sb=0):
    """First and last path step of an item (for the timeline)."""
    if it["kind"] in SPATIAL_KINDS and "step" in it and "end_step" in it:
        return [int(it["step"]), int(it["end_step"])]
    if it["kind"] in ("OBJECT", "OBJECT OK"):
        s = [n for n, p in enumerate(path) if p[1] >= it["b_frame"] - sb] or [len(path) - 1]
        return [s[0], s[0]]
    if it["kind"] in ("ENDS EARLY", "END DIFFERS"):
        return [len(path) - 1, len(path) - 1]
    if it["kind"] == "SLOW STEP":
        k0, k1, ax = it["a"][0] - sa, it["a"][1] - sa, 0
    else:
        ax, (k0, k1) = (0, it["a"]) if it["kind"] == "MORE TIME" else (1, it["b"])
    s = [n for n, p in enumerate(path) if k0 <= p[ax] <= k1] or [len(path) - 1]
    return [s[0], s[-1]]


def _track_steps(it, path, sb=0):
    """Map each frame index in `it["track_f"]` to its aligned path step so trajectories grow live with playback."""
    tr, tf = it.get("track"), it.get("track_f")
    if not tr or not tf or len(tr) != len(tf) or not path:
        return None
    n_p = len(path)
    out = []
    for f in tf:
        bf = max(0, int(f) - sb)
        s = next((k for k, (_, j) in enumerate(path) if j >= bf), n_p - 1)
        out.append(int(s))
    return out


def _jpegs(frames, width=320):
    out = []
    for f in frames:
        h, w = f.shape[:2]
        f = cv2.resize(f, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
        out.append(base64.b64encode(buf).decode())
    return out


def write_html(res, fa, fb, out, name_a, name_b, min_s=1.0, floor_items=None, floor_note="",
               obj_items=None, gated=None, verdict=None):
    shown, auto_verdict = summary(res, min_s, floor_items, obj_items)
    if verdict is None:
        verdict = auto_verdict
    if gated is None:
        gated = bool(floor_items is not None or obj_items is not None)
    badge_txt, badge_cls = diff_badge(shown, gated=gated, verdict=verdict)
    (sa, ea), (sb, eb) = res["trim_a"], res["trim_b"]
    sp = res.get("spatial")
    data = dict(
        A=_jpegs(fa[sa:ea]),
        B=_jpegs(fb[sb:eb]),
        path=res["path"],
        fps=res["fps"],
        sa=sa,
        sb=sb,
        items=[dict(
            kind=it["kind"],
            text=it["text"],
            steps=_steps(it, res["path"], sa, sb),
            jump=int(it["peak_step"]) if it["kind"] in ("MID-RUN DIFF", "MISSING OUTCOME", "EXTRA CHANGE", "WRONG PLACE", "OBJECT LOST", "SAME OUTCOME", "OBJECT DIFF", "ARM DIFF") else _steps(it, res["path"], sa, sb)[0],
            color=COLORS[it["kind"]],
            box=it.get("box"),
            label=it.get("object_name") or it["kind"],
            track=it.get("track"),
            track_steps=_track_steps(it, res["path"], sb),
            missing=("not placed" in it["text"] or "removed / missing" in it["text"]),
            info=bool(it.get("info", False)),
        ) for it in shown],
        spatial=dict(
            grid=int(sp["heat"].shape[1]),
            curve=[round(float(v), 3) for v in sp["curve"]],
            heat=base64.b64encode(sp["heat"].tobytes()).decode(),
            thr=float(sp["end_thr"]),
            mid_thr=float(sp.get("mid_thr", 0.52)),
            end_score=float(sp["end_score"]),
            peaks=sp["peaks"],
        ) if sp else None,
        explanation=res.get("explanation"),
    )
    sp_note = f" &middot; end diff score {sp['end_score']:.2f}" if sp else ""
    act_a, act_b = (ea - sa) / res["fps"], (eb - sb) / res["fps"]
    act_d = act_b - act_a
    act_note = f" (active {act_a:.1f} s &rarr; {act_b:.1f} s, {act_d:+.1f} s)" if (sa > 0 or sb > 0 or ea < res["len_a"] or eb < res["len_b"]) else ""
    warn_msg = res.get("start_scene_warning")
    warn_html = f'<div class="warn-banner"><b>Warning:</b> {html.escape(str(warn_msg))}</div>' if warn_msg else ""
    page = TEMPLATE.replace("__DATA__", json.dumps(data)).replace("__TITLE__", "diffvid report") \
        .replace("__A__", html.escape(str(name_a))).replace("__B__", html.escape(str(name_b))) \
        .replace("__VERDICT__", badge_txt).replace("__VCLASS__", badge_cls) \
        .replace("__WARN__", warn_html) \
        .replace("__LENS__", f"A {res['len_a'] / res['fps']:.1f} s, B {res['len_b'] / res['fps']:.1f} s{act_note}"
                             f" &middot; fingerprint {res['fp']}{sp_note} &middot; timing items &lt; {min_s:g} s hidden"
                             + (f" &middot; {html.escape(floor_note)}" if floor_note else ""))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(page)
    return verdict


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg:#f4f6f9; --card:#fff; --ink:#16202a; --muted:#5d6b78; --line:#d5dce3; --accent:#e11d48; }
@media (prefers-color-scheme: dark) { :root { --bg:#11151b; --card:#1a2029; --ink:#e6ebf0; --muted:#94a3b8; --line:#2b3544; --accent:#fb7185; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, "Segoe UI", sans-serif; }
main { max-width:1160px; margin:0 auto; padding:18px 16px 40px; display:grid; gap:14px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
h1 { font-size:20px; margin:0 0 4px; display:flex; align-items:center; gap:8px; }
h2 { font-size:13px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); margin:0 0 8px; }
.muted { color:var(--muted); font-size:12.5px; }
.verdict { display:inline-block; padding:2px 10px; border-radius:6px; font-weight:700; font-size:13px; color:#fff; }
.verdict.pass { background:#15803d; } .verdict.fail { background:#dc2626; } .verdict.diff { background:#ea580c; }
.warn-banner { margin-top:10px; padding:8px 11px; border-radius:8px; border:1px solid #f59e0b; background:rgba(245,158,11,.12); font-size:13px; }
.items { list-style:none; margin:10px 0 0; padding:0; display:grid; gap:5px; }
.items button { all:unset; cursor:pointer; display:flex; gap:8px; align-items:center; padding:6px 8px; border-radius:6px; width:100%; box-sizing:border-box; border:1px solid transparent; }
.items button:hover, .items button.active { background:var(--bg); border-color:var(--line); }
.tag { font-size:11px; font-weight:700; padding:1px 6px; border-radius:4px; color:#fff; flex:none; letter-spacing:.02em; }
.peaks { display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:10px; }
.steps-list { list-style:none; margin:8px 0 0; padding:0; display:grid; gap:6px; }
.steps-list button { all:unset; cursor:pointer; display:grid; grid-template-columns:76px 1fr auto; gap:10px; align-items:center; padding:7px 10px; border-radius:7px; border:1px solid var(--line); background:var(--bg); width:100%; box-sizing:border-box; }
.steps-list button:hover, .steps-list button.active { border-color:var(--accent); }
.st-pill { font-size:11px; font-weight:700; padding:2px 7px; border-radius:5px; text-align:center; color:#fff; letter-spacing:.02em; }
.st-OK { background:#15803d; } .st-SLOW { background:#d97706; } .st-MISSED { background:#dc2626; } .st-FAILED { background:#e11d48; }
.st-meta { font-size:12px; color:var(--muted); font-variant-numeric:tabular-nums; white-space:nowrap; }
.exp-head { font-size:15px; font-weight:600; margin:4px 0 8px; }
.exp-cause { padding:8px 11px; border-radius:8px; background:var(--bg); border-left:3px solid var(--accent); margin:6px 0 10px; font-size:13.5px; }
.exp-list { margin:6px 0 0; padding-left:18px; display:grid; gap:4px; font-size:13.5px; }
.exp-objs { display:grid; gap:5px; margin:8px 0; }
.exp-obj-btn { all:unset; cursor:pointer; display:flex; gap:8px; align-items:baseline; padding:5px 8px; border-radius:6px; background:var(--bg); border:1px solid var(--line); font-size:13px; }
.exp-obj-btn:hover { border-color:var(--accent); }
.exp-badge { font-size:11px; font-weight:700; padding:1px 7px; border-radius:4px; color:#fff; margin-left:6px; }
.exp-different { background:#dc2626; } .exp-same { background:#15803d; } .exp-uncertain { background:#64748b; }
.peak-card { border:1px solid var(--line); border-radius:8px; padding:8px; background:var(--bg); cursor:pointer; text-align:left; color:inherit; font:inherit; }
.peak-card:hover { border-color:var(--accent); }
.peak-pair { display:grid; grid-template-columns:1fr 1fr; gap:4px; margin-bottom:6px; }
.peak-pair canvas { width:100%; border-radius:4px; display:block; background:#000; }
.peak-meta { display:flex; justify-content:space-between; font-size:12px; font-variant-numeric:tabular-nums; }
.views { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.views.flicker { grid-template-columns:minmax(0, 680px); justify-content:center; }
@media (max-width:720px) { .views { grid-template-columns:1fr; } }
figure { margin:0; position:relative; }
.stage { position:relative; border-radius:8px; overflow:hidden; background:#000; line-height:0; }
.stage img { width:100%; display:block; }
.stage canvas { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
.badge { position:absolute; top:8px; left:8px; padding:2px 8px; border-radius:5px; font:700 12px/1.3 system-ui; color:#fff; background:rgba(15,23,42,.75); }
figcaption { margin-top:5px; display:flex; justify-content:space-between; font-variant-numeric:tabular-nums; font-size:13px; }
.toolbar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px; }
.controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:10px; }
.btn { padding:5px 11px; border-radius:6px; border:1px solid var(--line); background:var(--bg); color:var(--ink); cursor:pointer; font:13px/1.2 system-ui; }
.btn.active { background:var(--ink); color:var(--card); border-color:var(--ink); }
.sep { flex:1; }
input[type=range] { flex:1; min-width:160px; }
.spark-wrap { position:relative; margin-top:10px; border:1px solid var(--line); border-radius:6px; background:var(--bg); overflow:hidden; cursor:pointer; }
.spark-wrap canvas { width:100%; height:54px; display:block; }
.timeline { position:relative; height:18px; background:var(--bg); border-top:1px solid var(--line); }
.seg { position:absolute; top:2px; bottom:2px; border-radius:3px; cursor:pointer; min-width:4px; opacity:.92; }
.cursor { position:absolute; top:0; bottom:0; width:2px; background:var(--ink); pointer-events:none; z-index:4; }
.score-pill { font-variant-numeric:tabular-nums; font-size:12px; padding:2px 8px; border-radius:99px; border:1px solid var(--line); }
</style></head>
<body><main>
<section class="card">
  <h1>diffvid <span class="verdict __VCLASS__">__VERDICT__</span></h1>
  <div class="muted">A: __A__ &middot; B: __B__<br>__LENS__</div>
  __WARN__
  <ul class="items" id="items"></ul>
</section>
<section class="card" id="explain-card" style="display:none">
  <h2 id="explain-hdr">VLM Explanation</h2>
  <div class="exp-head" id="explain-head"></div>
  <div class="exp-cause" id="explain-cause" style="display:none"></div>
  <div class="exp-objs" id="explain-objs"></div>
  <ul class="exp-list" id="explain-obs"></ul>
</section>
<section class="card" id="peaks-card" style="display:none">
  <h2>Key Differences (click to jump)</h2>
  <div class="peaks" id="peaks"></div>
</section>
<section class="card">
  <div class="toolbar">
    <button class="btn active" id="ov-both">Heatmap + Box</button>
    <button class="btn" id="ov-box">Box only</button>
    <button class="btn" id="ov-off">Overlay off</button>
    <span class="sep"></span>
    <button class="btn active" id="mode-sbs">Side-by-Side</button>
    <button class="btn" id="mode-flick">Flicker A&#x2194;B</button>
    <span class="score-pill" id="step-score"></span>
  </div>
  <div class="views" id="views">
    <figure id="fig-a">
      <div class="stage"><img id="ia" alt="run A"><canvas id="oa"></canvas><span class="badge" id="ba">A</span></div>
      <figcaption><span id="ca"></span><span class="muted" id="ha"></span></figcaption>
    </figure>
    <figure id="fig-b">
      <div class="stage"><img id="ib" alt="run B"><canvas id="ob"></canvas><span class="badge" id="bb">B</span></div>
      <figcaption><span id="cb"></span><span class="muted" id="hb"></span></figcaption>
    </figure>
  </div>
  <div class="controls">
    <button class="btn" id="play">Play</button>
    <button class="btn" id="prev" title="Previous step (Left arrow)">&#x25C0;</button>
    <button class="btn" id="next" title="Next step (Right arrow)">&#x25B6;</button>
    <button class="btn" id="speed">1&times;</button>
    <input type="range" id="pos" min="0" value="0">
  </div>
  <div class="spark-wrap" id="spark-wrap">
    <canvas id="spark"></canvas>
    <div class="timeline" id="tl"></div>
    <div class="cursor" id="cur"></div>
  </div>
  <div class="muted" style="margin-top:6px">Red curve: emergent spatial diff along aligned frames (click or drag to scrub).
  Shortcuts: <b>Space</b> play/pause &middot; <b>&larr;/&rarr;</b> step &middot; <b>H</b> cycle overlay &middot; <b>F</b> flicker A&harr;B.</div>
</section>
</main>
<script>
const D = __DATA__;
const n = D.path.length, pos = document.getElementById("pos");
pos.max = Math.max(0, n - 1);

const SP = D.spatial;
let heatBytes = null, G = 16;
if (SP) {
  G = SP.grid;
  const bin = atob(SP.heat);
  heatBytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) heatBytes[i] = bin.charCodeAt(i);
}

const HASBOX = D.items.some(it => it.box && !it.info);   // boxed items without a heatmap (e.g. 'check') still show
let ovMode = SP ? "both" : (HASBOX ? "box" : "off");
let viewMode = "sbs";
let flickShowB = true, flickTimer = null;
let curStep = 0, playTimer = null, speedMul = 1;
let pinnedBox = null, pinnedColor = "#ff2d55", pinnedLabel = null, pinnedHideHeat = false, pinnedTrack = null, pinnedMissing = false;

const offCvs = document.createElement("canvas");
offCvs.width = G; offCvs.height = G;
const offCtx = offCvs.getContext("2d");

const BOXED = new Set(["END DIFF", "MID-RUN DIFF", "UNUSUAL"]);

function heatRGBA(v) {
  if (v < 0.22) return [0, 0, 0, 0];
  const t = Math.min(1, (v - 0.22) / 0.65);
  const r = 255;
  const g = Math.round(210 * (1 - t));
  const b = Math.round(40 + 60 * t);
  const a = Math.round((0.18 + 0.56 * t) * 255);
  return [r, g, b, a];
}

function peakBoxForStep(s) {
  if (!heatBytes) return null;
  const base = s * G * G;
  let mx = 0, mr = 0, mc = 0;
  for (let r = 0; r < G; r++) {
    for (let c = 0; c < G; c++) {
      const v = heatBytes[base + r * G + c] / 255;
      if (v > mx) { mx = v; mr = r; mc = c; }
    }
  }
  if (mx < 0.30) return null;
  const thr = Math.max(0.28, 0.60 * mx);
  const vis = new Uint8Array(G * G);
  const q = [[mr, mc]]; vis[mr * G + mc] = 1;
  let r0 = mr, r1 = mr, c0 = mc, c1 = mc;
  while (q.length) {
    const [r, c] = q.pop();
    if (r < r0) r0 = r; if (r > r1) r1 = r;
    if (c < c0) c0 = c; if (c > c1) c1 = c;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
      const nr = r + dr, nc = c + dc;
      if (nr >= 0 && nr < G && nc >= 0 && nc < G && !vis[nr * G + nc] && heatBytes[base + nr * G + nc] / 255 >= thr) {
        vis[nr * G + nc] = 1; q.push([nr, nc]);
      }
    }
  }
  return [c0 / G, r0 / G, (c1 + 1) / G, (r1 + 1) / G];
}

function drawOverlay(cvs, img, s, mode) {
  const w = img.naturalWidth || 320, h = img.naturalHeight || 240;
  if (cvs.width !== w || cvs.height !== h) { cvs.width = w; cvs.height = h; }
  const ctx = cvs.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  if (mode === "off") return;
  if (heatBytes && mode === "both" && !pinnedHideHeat) {
    const imgData = offCtx.createImageData(G, G);
    const base = s * G * G;
    for (let k = 0; k < G * G; k++) {
      const [r, g, b, a] = heatRGBA(heatBytes[base + k] / 255);
      imgData.data[k * 4] = r; imgData.data[k * 4 + 1] = g;
      imgData.data[k * 4 + 2] = b; imgData.data[k * 4 + 3] = a;
    }
    offCtx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offCvs, 0, 0, w, h);
  }
  function drawBoxWithTag(bx, col, tagText, dashed) {
    const [x0, y0, x1, y1] = bx;
    ctx.save();
    ctx.strokeStyle = col;
    ctx.lineWidth = Math.max(2, Math.round(w / 130));
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.strokeRect(x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h);
    ctx.restore();
    if (tagText && cvs === ob) {
      ctx.save();
      const fs = Math.max(10, Math.round(w / 30));
      ctx.font = `700 ${fs}px system-ui, sans-serif`;
      const tw = ctx.measureText(tagText).width;
      const pad = 4, bh = fs + 6;
      const rx = Math.max(2, Math.min(w - tw - 2 * pad - 2, x0 * w));
      const ry = (y0 * h - bh - 2 >= 2) ? (y0 * h - bh - 2) : Math.min(h - bh - 2, y0 * h + 2);
      ctx.fillStyle = col;
      ctx.fillRect(rx, ry, tw + 2 * pad, bh);
      ctx.fillStyle = "#fff";
      ctx.fillText(tagText, rx + pad, ry + fs + 1);
      ctx.restore();
    }
  }
  function drawTrackLine(tr, trSteps, curS) {
    if (!tr || tr.length < 2 || cvs !== ob) return;
    let pts = tr;
    if (trSteps && trSteps.length === tr.length && curS !== null && curS !== undefined) {
      pts = [];
      for (let i = 0; i < tr.length; i++) {
        if (trSteps[i] <= curS) pts.push(tr[i]);
      }
      if (pts.length < 2) return;
    }
    ctx.save();
    ctx.strokeStyle = "#facc15";
    ctx.fillStyle = "#facc15";
    ctx.lineWidth = Math.max(2.5, w / 110);
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.beginPath();
    pts.forEach(([tx, ty], i) => { if (i === 0) ctx.moveTo(tx * w, ty * h); else ctx.lineTo(tx * w, ty * h); });
    ctx.stroke();
    const [sx, sy] = pts[0], [ex, ey] = pts[pts.length - 1];
    ctx.fillStyle = "#22c55e";
    ctx.beginPath(); ctx.arc(sx * w, sy * h, Math.max(3.5, w / 78), 0, Math.PI * 2); ctx.fill();
    let [px, py] = pts[pts.length - 2];
    if (Math.abs(ex - px) + Math.abs(ey - py) < 1e-4 && pts.length >= 3) [px, py] = pts[pts.length - 3];
    const ang = Math.atan2((ey - py) * h, (ex - px) * w), hl = Math.max(8, w / 34);
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.moveTo(ex * w, ey * h);
    ctx.lineTo(ex * w - hl * Math.cos(ang - 0.45), ey * h - hl * Math.sin(ang - 0.45));
    ctx.lineTo(ex * w - hl * Math.cos(ang + 0.45), ey * h - hl * Math.sin(ang + 0.45));
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }
  if (pinnedBox) {
    drawBoxWithTag(pinnedBox, pinnedColor, pinnedLabel, pinnedMissing);
    if (pinnedTrack) drawTrackLine(pinnedTrack, null, null);
  } else {
    // 1) Progressive yellow motion trails grow strictly behind the moving object up to current step `s`
    D.items.forEach(it => {
      if (it.info || !it.track) return;
      const tStart = (it.track_steps && it.track_steps.length) ? it.track_steps[0] : it.steps[0];
      if (tStart <= s && s <= it.steps[1]) {
        drawTrackLine(it.track, it.track_steps || null, s);
      }
    });
    // 2) Outcome boxes appear ONLY once the object/change has actually settled/dropped (`s >= it.steps[0]`)
    const actives = D.items.filter(it => !it.info && it.box && it.steps[0] <= s && s <= it.steps[1]);
    if (actives.length) {
      actives.forEach(it => {
        drawBoxWithTag(it.box, it.color, it.label || it.kind, Boolean(it.missing));
      });
    } else {
      const live = D.items.find(it => !it.info && BOXED.has(it.kind) && it.steps[0] <= s && s <= it.steps[1]);
      const box = live ? peakBoxForStep(s) : null;
      if (box) drawBoxWithTag(box, live.color, live.kind);
    }
  }
}

const ia = document.getElementById("ia"), ib = document.getElementById("ib");
const oa = document.getElementById("oa"), ob = document.getElementById("ob");
ia.onload = () => drawOverlay(oa, ia, curStep, ovMode);
ib.onload = () => drawOverlay(ob, ib, curStep, ovMode);

function show(s, opts) {
  s = Math.max(0, Math.min(n - 1, s));
  if (!opts || !opts.keepPin) { pinnedBox = null; pinnedLabel = null; pinnedHideHeat = false; pinnedTrack = null; pinnedMissing = false; }
  curStep = s; pos.value = s;
  const [i, j] = D.path[s];
  const ta = ((i + D.sa) / D.fps).toFixed(1), tb = ((j + D.sb) / D.fps).toFixed(1);
  if (viewMode === "flick") {
    ia.src = "data:image/jpeg;base64," + (flickShowB ? D.B[j] : D.A[i]);
    document.getElementById("ba").textContent = flickShowB ? "B " + tb + " s" : "A " + ta + " s";
    document.getElementById("ca").textContent = "A " + ta + " s  |  B " + tb + " s (flickering)";
  } else {
    ia.src = "data:image/jpeg;base64," + D.A[i];
    ib.src = "data:image/jpeg;base64," + D.B[j];
    document.getElementById("ba").textContent = "A";
    document.getElementById("bb").textContent = "B";
    document.getElementById("ca").textContent = "A " + ta + " s";
    document.getElementById("cb").textContent = "B " + tb + " s";
  }
  if (ia.complete) drawOverlay(oa, ia, curStep, ovMode);
  if (ib.complete) drawOverlay(ob, ib, curStep, ovMode);
  document.getElementById("cur").style.left = (100 * s / Math.max(1, n - 1)) + "%";
  const pill = document.getElementById("step-score");
  if (SP) {
    const v = SP.curve[s];
    pill.textContent = "spatial diff " + v.toFixed(2) + (v >= SP.mid_thr ? " (SPIKE)" : v >= SP.thr ? " (ELEVATED)" : "");
    pill.style.borderColor = v >= SP.thr ? "#e11d48" : "";
    pill.style.color = v >= SP.thr ? "#e11d48" : "";
  } else {
    pill.style.display = "none";
  }
}

function drawSpark() {
  const cvs = document.getElementById("spark");
  const rect = cvs.getBoundingClientRect();
  const w = Math.max(300, Math.round(rect.width * (window.devicePixelRatio || 1)));
  const h = Math.round(54 * (window.devicePixelRatio || 1));
  cvs.width = w; cvs.height = h;
  const ctx = cvs.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  if (!SP || !SP.curve.length) { cvs.style.display = "none"; return; }
  const maxV = Math.max(1.0, SP.mid_thr * 1.35, ...SP.curve);
  const ty = h - (SP.thr / maxV) * (h - 6) - 3;
  ctx.save();
  ctx.strokeStyle = "rgba(225,29,72,0.4)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(0, ty); ctx.lineTo(w, ty); ctx.stroke();
  ctx.restore();
  ctx.beginPath();
  for (let s = 0; s < n; s++) {
    const x = (s / Math.max(1, n - 1)) * w;
    const y = h - (SP.curve[s] / maxV) * (h - 6) - 3;
    if (s === 0) ctx.moveTo(x, h);
    ctx.lineTo(x, y);
  }
  ctx.lineTo(w, h); ctx.closePath();
  ctx.fillStyle = "rgba(225,29,72,0.20)";
  ctx.fill();
  ctx.beginPath();
  for (let s = 0; s < n; s++) {
    const x = (s / Math.max(1, n - 1)) * w;
    const y = h - (SP.curve[s] / maxV) * (h - 6) - 3;
    if (s === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "#e11d48";
  ctx.lineWidth = Math.max(1.5, window.devicePixelRatio || 1);
  ctx.stroke();
}

const sw = document.getElementById("spark-wrap");
let dragging = false;
function seekFromEvent(e) {
  const r = sw.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width)));
  show(Math.round(frac * (n - 1)));
}
sw.onpointerdown = e => { dragging = true; sw.setPointerCapture(e.pointerId); seekFromEvent(e); };
sw.onpointermove = e => { if (dragging) seekFromEvent(e); };
sw.onpointerup = () => { dragging = false; };

const list = document.getElementById("items"), tl = document.getElementById("tl");
if (!D.items.length) list.innerHTML = "<li class='muted'>No differences spotted above threshold.</li>";
const itemBtns = [];
D.items.forEach((it, idx) => {
  const li = document.createElement("li"), b = document.createElement("button");
  b.innerHTML = `<span class="tag" style="background:${it.color}">${it.kind}</span><span>${it.text}</span>`;
  b.onclick = () => {
    itemBtns.forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    if ((it.kind === "SETUP DIFF" || it.kind === "END DIFF" || it.kind === "MISSING OUTCOME" ||
         it.kind === "EXTRA CHANGE" || it.kind === "WRONG PLACE" || it.kind === "OBJECT LOST" ||
         it.kind === "SAME OUTCOME" || it.kind === "OBJECT DIFF" || it.kind === "ARM DIFF") && it.box) {
      pinnedBox = it.box; pinnedColor = it.color; pinnedLabel = it.label || it.kind; pinnedTrack = it.track || null; pinnedMissing = Boolean(it.missing);
      pinnedHideHeat = (it.kind === "SETUP DIFF" || it.kind === "SAME OUTCOME");
      show(it.kind === "SETUP DIFF" ? 0 : it.jump, { keepPin: true });
    } else {
      pinnedBox = null; pinnedHideHeat = false; pinnedTrack = null; pinnedMissing = false;
      show(it.jump);
    }
  };
  itemBtns.push(b);
  li.appendChild(b); list.appendChild(li);
  if (!it.info) {
    const seg = document.createElement("div");
    seg.className = "seg"; seg.style.background = it.color; seg.title = it.kind + ": " + it.text;
    seg.style.left = (100 * it.steps[0] / Math.max(1, n - 1)) + "%";
    seg.style.width = (100 * (it.steps[1] - it.steps[0]) / Math.max(1, n - 1)) + "%";
    seg.onclick = e => { e.stopPropagation(); b.click(); };
    tl.appendChild(seg);
  }
});

const PEAKS = SP && SP.peaks ? SP.peaks.filter(pk => pk.label !== "Peak diff") : [];
if (PEAKS.length) {
  document.getElementById("peaks-card").style.display = "";
  const container = document.getElementById("peaks");
  PEAKS.forEach(pk => {
    const [i, j] = D.path[pk.step];
    const card = document.createElement("button");
    card.className = "peak-card";
    card.innerHTML = `<div class="peak-pair"><canvas></canvas><canvas></canvas></div>` +
      `<div class="peak-meta"><b>${pk.label}</b><span>A ${((i+D.sa)/D.fps).toFixed(1)}s / B ${((j+D.sb)/D.fps).toFixed(1)}s &middot; ${pk.score.toFixed(2)}</span></div>`;
    card.onclick = () => {
      if (pk.box) {
        pinnedBox = pk.box; pinnedColor = "#ff2d55"; pinnedHideHeat = false;
        show(pk.step, { keepPin: true });
      } else {
        show(pk.step);
      }
    };
    container.appendChild(card);
    const [ca, cb] = card.querySelectorAll("canvas");
    [[ca, D.A[i], false], [cb, D.B[j], true]].forEach(([cvs, b64, withBox]) => {
      const im = new Image();
      im.onload = () => {
        cvs.width = im.naturalWidth; cvs.height = im.naturalHeight;
        const ctx = cvs.getContext("2d");
        ctx.drawImage(im, 0, 0);
        if (withBox && pk.box) {
          const [x0, y0, x1, y1] = pk.box;
          ctx.strokeStyle = "#ff2d55"; ctx.lineWidth = Math.max(3, Math.round(cvs.width / 80));
          ctx.strokeRect(x0 * cvs.width, y0 * cvs.height, (x1 - x0) * cvs.width, (y1 - y0) * cvs.height);
        }
      };
      im.src = "data:image/jpeg;base64," + b64;
    });
  });
}

function setOv(m) {
  ovMode = m;
  [["ov-both","both"],["ov-box","box"],["ov-off","off"]].forEach(([id, v]) =>
    document.getElementById(id).classList.toggle("active", v === m));
  drawOverlay(oa, ia, curStep, ovMode);
  drawOverlay(ob, ib, curStep, ovMode);
}
document.getElementById("ov-both").onclick = () => setOv("both");
document.getElementById("ov-box").onclick = () => setOv("box");
document.getElementById("ov-off").onclick = () => setOv("off");
if (!SP) {
  document.getElementById("ov-both").style.display = "none";
  if (HASBOX) setOv("box");
  else ["ov-box","ov-off"].forEach(id => document.getElementById(id).style.display = "none");
}

function setView(m) {
  viewMode = m;
  document.getElementById("mode-sbs").classList.toggle("active", m === "sbs");
  document.getElementById("mode-flick").classList.toggle("active", m === "flick");
  document.getElementById("views").classList.toggle("flicker", m === "flick");
  document.getElementById("fig-b").style.display = m === "flick" ? "none" : "";
  if (flickTimer) { clearInterval(flickTimer); flickTimer = null; }
  if (m === "flick") {
    flickTimer = setInterval(() => { flickShowB = !flickShowB; show(curStep, { keepPin: true }); }, 420);
  }
  show(curStep, { keepPin: true });
}
document.getElementById("mode-sbs").onclick = () => setView("sbs");
document.getElementById("mode-flick").onclick = () => setView("flick");

function togglePlay() {
  const btn = document.getElementById("play");
  if (playTimer) { clearInterval(playTimer); playTimer = null; btn.textContent = "Play"; return; }
  btn.textContent = "Pause";
  playTimer = setInterval(() => { show(curStep >= n - 1 ? 0 : curStep + 1); }, 1000 / (D.fps * speedMul));
}
document.getElementById("play").onclick = togglePlay;
document.getElementById("prev").onclick = () => show(curStep - 1);
document.getElementById("next").onclick = () => show(curStep + 1);
document.getElementById("speed").onclick = e => {
  speedMul = speedMul === 1 ? 2 : speedMul === 2 ? 0.5 : 1;
  e.target.textContent = speedMul + "\u00d7";
  if (playTimer) { togglePlay(); togglePlay(); }
};
pos.oninput = () => show(+pos.value);
window.addEventListener("resize", drawSpark);
window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); show(curStep - 1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); show(curStep + 1); }
  else if (e.key.toLowerCase() === "h" && SP) setOv(ovMode === "both" ? "box" : ovMode === "box" ? "off" : "both");
  else if (e.key.toLowerCase() === "f") setView(viewMode === "sbs" ? "flick" : "sbs");
});

const EXP = D.explanation;
if (EXP && (EXP.headline || (EXP.observations && EXP.observations.length))) {
  document.getElementById("explain-card").style.display = "";
  const om = EXP.outcome_match || "uncertain";
  const hdr = document.getElementById("explain-hdr");
  hdr.innerHTML = `VLM Explanation <span class="muted">(${EXP.model || "local VLM"})</span>` +
    `<span class="exp-badge exp-${om}">${om.toUpperCase()}</span>`;
  document.getElementById("explain-head").textContent = EXP.headline || "";
  if (EXP.root_cause && EXP.root_cause.toLowerCase() !== "none") {
    const cEl = document.getElementById("explain-cause");
    cEl.style.display = "";
    cEl.innerHTML = `<b>Root cause:</b> `;
    cEl.appendChild(document.createTextNode(EXP.root_cause));
  }
  const boxedItems = D.items.filter(it => !it.info && it.box &&
    ["OBJECT DIFF","END DIFF","MISSING OUTCOME","EXTRA CHANGE","WRONG PLACE","OBJECT LOST"].includes(it.kind));
  const objsEl = document.getElementById("explain-objs");
  (EXP.object_diffs || []).forEach(od => {
    const btn = document.createElement("button");
    btn.className = "exp-obj-btn";
    const bid = od.box_id != null ? Number(od.box_id) : null;
    const tag = bid ? `<span class="tag" style="background:#0d9488">#${bid}</span>` : `<span class="tag" style="background:#64748b">OBJ</span>`;
    btn.innerHTML = `${tag}<span><b></b> <span></span></span>`;
    btn.querySelector("b").textContent = od.object || "Object";
    btn.querySelector("span > span").textContent = od.what_happened ? `— ${od.what_happened}` : "";
    const targetIt = (bid && bid >= 1 && bid <= boxedItems.length) ? boxedItems[bid - 1] : null;
    if (targetIt) {
      btn.onclick = () => {
        pinnedBox = targetIt.box; pinnedColor = targetIt.color; pinnedLabel = od.object || targetIt.label;
        pinnedTrack = targetIt.track || null; pinnedMissing = Boolean(targetIt.missing); pinnedHideHeat = false;
        show(targetIt.jump, { keepPin: true });
      };
    } else {
      btn.style.cursor = "default";
    }
    objsEl.appendChild(btn);
  });
  const obsEl = document.getElementById("explain-obs");
  (EXP.observations || []).forEach(o => {
    const li = document.createElement("li");
    li.textContent = o;
    obsEl.appendChild(li);
  });
}

drawSpark();
const OUTCOME_KINDS = new Set(["OBJECT DIFF", "END DIFF", "ARM DIFF", "MISSING OUTCOME", "EXTRA CHANGE", "WRONG PLACE", "OBJECT LOST"]);
const firstOutcome = D.items.find(it => !it.info && OUTCOME_KINDS.has(it.kind));
const firstExec = firstOutcome || D.items.find(it => !it.info);
show(firstOutcome ? (n - 1) : (firstExec ? firstExec.jump : 0));
</script></body></html>
"""
