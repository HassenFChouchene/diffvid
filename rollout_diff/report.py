"""Plain-text summary and a single-file HTML report (frames embedded, no internet needed)."""
import base64
import html
import json

import cv2

COLORS = {"MORE TIME": "#d97706", "ENDS EARLY": "#dc2626", "SKIPPED": "#7c3aed", "LESS TIME": "#2563eb",
          "SLOW STEP": "#b91c1c", "END DIFFERS": "#be185d", "OBJECT": "#0f766e",
          "OBJECT OK": "#15803d"}
FAILS = {"SLOW STEP", "END DIFFERS", "ENDS EARLY", "SKIPPED", "OBJECT"}


def summary(res, min_s=1.0, floor_items=None, obj_items=None):
    """One line per item that matters (>= min_s seconds), the verdict, and the items with their texts.

    A run fails when B does something different: SKIPPED, ENDS EARLY, a MORE TIME item whose 'extra' part
    (looks different: a retry, something new) is >= min_s, or an OBJECT item (the object ends elsewhere or is
    gone). When the object check confirmed the outcome (OBJECT OK), a video that is shorter than the other
    does not fail: ENDS EARLY (B stops before A's motion after the task, e.g. the return to rest) and MORE TIME
    at A's last frame (B goes on after A's video ends) are listed only. Only being slower fails only with a calibration (SLOW STEP: outside the learned normal band), because
    good runs of one job often differ by 1-2 s per step (spinning table, no calibration: 'any step 1 s slower
    fails' failed 8-12 of 24 good runs, this rule 1)."""
    fps, sa, sb = res["fps"], res["trim_a"][0], res["trim_b"][0]
    ta = lambda k: f"{(k + sa) / fps:.1f}"
    tb = lambda k: f"{(k + sb) / fps:.1f}"
    shown = []
    outcome_ok = any(it["kind"] == "OBJECT OK" for it in obj_items or [])
    a_end = res["trim_a"][1] - res["trim_a"][0] - 1                 # A's last frame on the path
    after = lambda it: outcome_ok and it["kind"] == "MORE TIME" and it["a"][1] >= a_end
    for it in floor_items or []:
        if it["kind"] == "SLOW STEP":
            text = (f"A {it['a'][0] / fps:.1f}-{it['a'][1] / fps:.1f} s took {it['took']:.1f} s in B, "
                    f"normally {it["normal"]:.1f} +/- {it['spread']:.2f} s")
        else:
            text = f"B's final view differs from good runs (distance {it['dist']:.2f}, normal up to {it['thr']:.2f})"
        shown.append(dict(it, text=text, untrimmed=True))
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
    fail = any(it["kind"] in FAILS - ({"ENDS EARLY"} if outcome_ok else set()) for it in shown) or \
        any(it["kind"] == "MORE TIME" and it["extra"] / fps >= min_s and not after(it) for it in shown)
    return shown, "FAIL" if fail else "PASS"


def _steps(it, path, sa=0, sb=0):
    """First and last path step of an item (for the timeline)."""
    if it["kind"] in ("OBJECT", "OBJECT OK"):          # untrimmed B frame
        s = [n for n, p in enumerate(path) if p[1] >= it["b_frame"] - sb] or [len(path) - 1]
        return [s[0], s[0]]
    if it["kind"] in ("ENDS EARLY", "END DIFFERS"):
        return [len(path) - 1, len(path) - 1]
    if it["kind"] == "SLOW STEP":                      # untrimmed A frames
        k0, k1, ax = it["a"][0] - sa, it["a"][1] - sa, 0
    else:
        ax, (k0, k1) = (0, it["a"]) if it["kind"] == "MORE TIME" else (1, it["b"])
    s = [n for n, p in enumerate(path) if k0 <= p[ax] <= k1] or [len(path) - 1]
    return [s[0], s[-1]]


def _jpegs(frames, width=320):
    out = []
    for f in frames:
        h, w = f.shape[:2]
        f = cv2.resize(f, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
        out.append(base64.b64encode(buf).decode())
    return out


def write_html(res, fa, fb, out, name_a, name_b, min_s=1.0, floor_items=None, floor_note="",
               obj_items=None):
    shown, verdict = summary(res, min_s, floor_items, obj_items)
    (sa, ea), (sb, eb) = res["trim_a"], res["trim_b"]
    data = dict(A=_jpegs(fa[sa:ea]), B=_jpegs(fb[sb:eb]), path=res["path"], fps=res["fps"], sa=sa, sb=sb,
                items=[dict(kind=it["kind"], text=it["text"], steps=_steps(it, res["path"], sa, sb),
                            color=COLORS[it["kind"]]) for it in shown])
    page = TEMPLATE.replace("__DATA__", json.dumps(data)).replace("__TITLE__", "rollout-diff report") \
        .replace("__A__", html.escape(str(name_a))).replace("__B__", html.escape(str(name_b))) \
        .replace("__VERDICT__", verdict).replace("__VCLASS__", verdict.lower()) \
        .replace("__LENS__", f"A {res['len_a'] / res['fps']:.1f} s, B {res['len_b'] / res['fps']:.1f} s"
                             f" &middot; fingerprint {res['fp']} &middot; items shorter than {min_s:g} s hidden"
                             + (f" &middot; {html.escape(floor_note)}" if floor_note else ""))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(page)
    return verdict


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg:#f6f7f9; --card:#fff; --ink:#16202a; --muted:#5d6b78; --line:#d5dce3; }
@media (prefers-color-scheme: dark) { :root { --bg:#12161b; --card:#1b2128; --ink:#e6ebf0; --muted:#9aa7b3; --line:#2d3640; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, "Segoe UI", sans-serif; }
main { max-width:1100px; margin:0 auto; padding:18px 16px 40px; display:grid; gap:14px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
h1 { font-size:20px; margin:0 0 4px; }
.muted { color:var(--muted); font-size:12.5px; }
.verdict { display:inline-block; padding:2px 10px; border-radius:6px; font-weight:700; margin-left:8px; color:#fff; }
.verdict.pass { background:#15803d; } .verdict.fail { background:#dc2626; }
.items { list-style:none; margin:8px 0 0; padding:0; display:grid; gap:6px; }
.items button { all:unset; cursor:pointer; display:flex; gap:8px; align-items:center; padding:6px 8px; border-radius:6px; width:100%; box-sizing:border-box; }
.items button:hover { background:var(--bg); }
.dot { width:10px; height:10px; border-radius:50%; flex:none; }
.views { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
@media (max-width:700px) { .views { grid-template-columns:1fr; } }
figure { margin:0; } figure img { width:100%; border-radius:8px; display:block; background:#000; }
figcaption { margin-top:4px; font-variant-numeric:tabular-nums; }
.controls { display:flex; gap:10px; align-items:center; margin-top:10px; }
.controls button { padding:6px 12px; border-radius:6px; border:1px solid var(--line); background:var(--bg); color:var(--ink); cursor:pointer; }
input[type=range] { flex:1; }
.timeline { position:relative; height:18px; background:var(--bg); border:1px solid var(--line); border-radius:5px; margin-top:8px; }
.seg { position:absolute; top:2px; bottom:2px; border-radius:3px; cursor:pointer; min-width:4px; }
.cursor { position:absolute; top:-3px; bottom:-3px; width:2px; background:var(--ink); }
</style></head>
<body><main>
<section class="card">
  <h1>rollout-diff <span class="verdict __VCLASS__">__VERDICT__</span></h1>
  <div class="muted">A: __A__ &middot; B: __B__<br>__LENS__</div>
  <ul class="items" id="items"></ul>
</section>
<section class="card">
  <div class="views">
    <figure><img id="ia" alt="run A"><figcaption id="ca"></figcaption></figure>
    <figure><img id="ib" alt="run B"><figcaption id="cb"></figcaption></figure>
  </div>
  <div class="controls"><button id="play">Play</button><input type="range" id="pos" min="0" value="0"></div>
  <div class="timeline" id="tl"><div class="cursor" id="cur"></div></div>
  <div class="muted" style="margin-top:6px">The slider walks along the alignment: A and B always show the same moment of the job.
  Coloured bars are the items above; click one to jump there.</div>
</section>
</main>
<script>
const D = __DATA__;
const n = D.path.length, pos = document.getElementById("pos");
pos.max = n - 1;
function show(s) {
  s = Math.max(0, Math.min(n - 1, s)); pos.value = s;
  const [i, j] = D.path[s];
  document.getElementById("ia").src = "data:image/jpeg;base64," + D.A[i];
  document.getElementById("ib").src = "data:image/jpeg;base64," + D.B[j];
  document.getElementById("ca").textContent = "A " + ((i + D.sa) / D.fps).toFixed(1) + " s";
  document.getElementById("cb").textContent = "B " + ((j + D.sb) / D.fps).toFixed(1) + " s";
  document.getElementById("cur").style.left = (100 * s / Math.max(1, n - 1)) + "%";
}
const list = document.getElementById("items"), tl = document.getElementById("tl");
if (!D.items.length) list.innerHTML = "<li class='muted'>No differences above the threshold.</li>";
D.items.forEach(it => {
  const li = document.createElement("li"), b = document.createElement("button");
  b.innerHTML = `<span class="dot" style="background:${it.color}"></span><span><b>${it.kind}</b> ${it.text}</span>`;
  b.onclick = () => show(it.steps[0]);
  li.appendChild(b); list.appendChild(li);
  const seg = document.createElement("div");
  seg.className = "seg"; seg.style.background = it.color; seg.title = it.text;
  seg.style.left = (100 * it.steps[0] / Math.max(1, n - 1)) + "%";
  seg.style.width = (100 * (it.steps[1] - it.steps[0]) / Math.max(1, n - 1)) + "%";
  seg.onclick = () => show(it.steps[0]);
  tl.appendChild(seg);
});
pos.oninput = () => show(+pos.value);
let timer = null;
document.getElementById("play").onclick = e => {
  if (timer) { clearInterval(timer); timer = null; e.target.textContent = "Play"; return; }
  e.target.textContent = "Pause";
  timer = setInterval(() => { if (+pos.value >= n - 1) pos.value = -1; show(+pos.value + 1); }, 1000 / D.fps);
};
show(0);
</script></body></html>
"""
