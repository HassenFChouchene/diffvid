"""Live fixed-camera workcell QA & cycle monitor for diffvid.

Watches a USB webcam, RTSP camera, folder of MP4s, or Hugging Face LeRobot dataset stream,
automatically segments each work cycle (IDLE -> ACTIVE -> SETTLED), checks it against a taught
`.teach` model, serves a live industrial Operator HMI over HTTP, logs structured JSONL events,
and optionally POSTs PASS/FAIL alerts to a webhook (PLC / robot controller / Slack / ERP).

Usage:
    diffvid watch task.teach --source 0 --port 8080
    diffvid watch task.teach --source rtsp://cam/stream --webhook http://plc/hook
    diffvid watch task.teach --source Mazytomo/eval_act_so101_test --cam phone --episodes 0-4
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import queue
import socketserver
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


# ---------------------------------------------------------------- cycle segmentation
def _frame_motion(prev_gray: np.ndarray, cur_gray: np.ndarray) -> float:
    """Mean absolute luminance change [0..255] on a downsampled grayscale frame."""
    return float(np.mean(np.abs(cur_gray.astype(np.float32) - prev_gray.astype(np.float32))))


def _to_small_gray(rgb: np.ndarray) -> np.ndarray:
    small = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)


class CycleDetector:
    """Deterministic IDLE -> ACTIVE -> SETTLED work-cycle segmenter for a fixed camera."""

    def __init__(
        self,
        fps: float = 10.0,
        motion_thr: float = 3.2,
        start_sec: float = 0.4,
        settle_sec: float = 1.5,
        min_cycle_sec: float = 1.5,
        max_cycle_sec: float = 120.0,
        preroll_sec: float = 0.6,
    ):
        self.fps = float(max(fps, 1.0))
        self.motion_thr = float(motion_thr)
        self.start_frames = max(1, int(round(start_sec * self.fps)))
        self.settle_frames = max(1, int(round(settle_sec * self.fps)))
        self.min_cycle_frames = max(2, int(round(min_cycle_sec * self.fps)))
        self.max_cycle_frames = max(self.min_cycle_frames + 1, int(round(max_cycle_sec * self.fps)))
        self.preroll: collections.deque[np.ndarray] = collections.deque(
            maxlen=max(2, int(round(preroll_sec * self.fps)))
        )

        self.state = "IDLE"
        self.last_motion = 0.0
        self._prev_gray: np.ndarray | None = None
        self._active_streak = 0
        self._still_streak = 0
        self._buf: list[np.ndarray] = []
        self._start_ts: float = 0.0

    def reset(self) -> None:
        self.state = "IDLE"
        self.last_motion = 0.0
        self._prev_gray = None
        self._active_streak = 0
        self._still_streak = 0
        self._buf.clear()
        self.preroll.clear()

    def push(self, rgb: np.ndarray, ts: float | None = None) -> dict | None:
        """Feed one RGB frame; returns a completed cycle dict when a cycle settles, else None."""
        now = time.time() if ts is None else float(ts)
        gray = _to_small_gray(rgb)
        if self._prev_gray is None:
            self._prev_gray = gray
            self.preroll.append(rgb.copy())
            return None

        mot = _frame_motion(self._prev_gray, gray)
        self._prev_gray = gray
        self.last_motion = mot

        if self.state == "IDLE":
            self.preroll.append(rgb.copy())
            if mot >= self.motion_thr:
                self._active_streak += 1
                if self._active_streak >= self.start_frames:
                    self.state = "ACTIVE"
                    self._buf = list(self.preroll)
                    self._start_ts = now - (len(self._buf) / self.fps)
                    self._still_streak = 0
            else:
                self._active_streak = 0
            return None

        # ACTIVE
        self._buf.append(rgb.copy())
        if mot < self.motion_thr:
            self._still_streak += 1
        else:
            self._still_streak = 0

        settled = self._still_streak >= self.settle_frames
        timed_out = len(self._buf) >= self.max_cycle_frames
        if settled or timed_out:
            return self._emit(now)
        return None

    def flush(self, ts: float | None = None) -> dict | None:
        """Force-emit any active cycle at end-of-clip (used for recorded stream replay)."""
        if self.state != "ACTIVE" and len(self._buf) < self.min_cycle_frames:
            return None
        now = time.time() if ts is None else float(ts)
        return self._emit(now, force=True)

    def _emit(self, end_ts: float, force: bool = False) -> dict | None:
        frames = list(self._buf)
        self._buf.clear()
        self.state = "IDLE"
        self._active_streak = 0
        self._still_streak = 0
        if not force and len(frames) < self.min_cycle_frames:
            return None
        if len(frames) < 2:
            return None
        dur = max(0.1, len(frames) / self.fps)
        return dict(
            frames=np.stack(frames, axis=0),
            start_ts=self._start_ts or (end_ts - dur),
            end_ts=end_ts,
            duration_s=round(dur, 2),
        )


# ---------------------------------------------------------------- annotation & webhooks
def annotate_cycle_frame(rgb: np.ndarray, claims: list[dict], verdict: str, cycle_id: int) -> np.ndarray:
    """Draw crisp defect boxes + PASS/FAIL banner on an RGB frame and return BGR uint8."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    H, W = bgr.shape[:2]
    for c in claims:
        box = c.get("box")
        if not box or len(box) != 4:
            continue
        x0, y0, x1, y1 = [int(round(v * d)) for v, d in zip(box, (W, H, W, H))]
        is_fail = c.get("type", "failure") == "failure"
        col = (60, 65, 240) if is_fail else (30, 185, 245)
        cv2.rectangle(bgr, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
        lbl = str(c.get("kind", "DEFECT"))
        ty = max(18, y0 - 6)
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        tx = min(max(4, x0), max(4, W - tw - 10))
        cv2.rectangle(bgr, (tx - 2, ty - th - 4), (tx + tw + 4, ty + 3), col, -1)
        cv2.putText(bgr, lbl, (tx + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    bar_col = (40, 155, 65) if verdict == "PASS" else (45, 55, 220)
    cv2.rectangle(bgr, (0, 0), (W, 30), (16, 18, 22), -1)
    cv2.rectangle(bgr, (0, 0), (8, 30), bar_col, -1)
    cv2.putText(
        bgr,
        f"CYCLE #{cycle_id:04d}  |  {verdict}",
        (16, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    return bgr


def _post_webhook(url: str, payload: dict, log=print) -> None:
    def _send():
        try:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "diffvid-watch/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                resp.read()
        except Exception as e:
            if log:
                log(f"[watch] webhook warning ({url}): {e}")

    threading.Thread(target=_send, daemon=True).start()


# ---------------------------------------------------------------- watch session
class WatchSession:
    """Thread-safe station state: runs check() on completed cycles, logs JSONL, serves HMI telemetry."""

    def __init__(
        self,
        model: dict,
        station_name: str = "Station 1",
        fps: float = 10.0,
        small_parts: bool = False,
        ignore_distractors: bool = False,
        out_dir: Path | None = None,
        webhook_url: str | None = None,
        checker: Callable[[np.ndarray], tuple[list[dict], np.ndarray]] | None = None,
        mask_model=None,
        match_model=None,
        w_refs: list[dict] | None = None,
        log=print,
    ):
        self.model = model
        self.station_name = station_name
        self.fps = float(fps)
        self.small_parts = bool(small_parts)
        self.ignore_distractors = bool(ignore_distractors)
        self.out_dir = Path(out_dir) if out_dir is not None else None
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = (self.out_dir / "events.jsonl") if self.out_dir is not None else None
        self.webhook_url = webhook_url
        self._custom_checker = checker
        self._mask_model = mask_model
        self._match_model = match_model
        self._w_refs = w_refs
        self._log = log

        self._lock = threading.Lock()
        self._latest_rgb: np.ndarray | None = None
        self._latest_jpeg: bytes = b""
        self._detector_state = "IDLE"
        self._motion = 0.0
        self._checking = False
        self._manual_check_event = threading.Event()
        self._stop_event = threading.Event()

        self._cycle_seq = 0
        self._total = 0
        self._passed = 0
        self._failed = 0
        self._dur_sum = 0.0
        self._defect_counts: dict[str, int] = {}
        self._history: list[dict] = []
        self._snapshots: dict[int, bytes] = {}
        self._started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._work_q: queue.Queue = queue.Queue(maxsize=4)
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._work_q.put_nowait(None)
        except queue.Full:
            pass

    def request_manual_check(self) -> None:
        self._manual_check_event.set()

    def pop_manual_check(self) -> bool:
        if self._manual_check_event.is_set():
            self._manual_check_event.clear()
            return True
        return False

    def reset_shift(self) -> None:
        with self._lock:
            self._total = 0
            self._passed = 0
            self._failed = 0
            self._dur_sum = 0.0
            self._defect_counts.clear()
            self._history.clear()
            self._snapshots.clear()
            self._started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    def update_live_frame(self, rgb: np.ndarray, state: str, motion: float) -> None:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        with self._lock:
            self._latest_rgb = rgb
            if ok:
                self._latest_jpeg = enc.tobytes()
            self._detector_state = state
            self._motion = float(motion)

    def submit_cycle(self, cycle: dict, source_label: str = "live") -> None:
        try:
            self._work_q.put_nowait((cycle, source_label))
        except queue.Full:
            if self._log:
                self._log("[watch] inspection queue full; dropping oldest queued cycle")

    def wait_idle(self, timeout: float = 30.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                busy = self._checking or (not self._work_q.empty())
            if not busy:
                return
            time.sleep(0.05)

    def _run_check(self, frames: np.ndarray) -> tuple[list[dict], np.ndarray]:
        if self._custom_checker is not None:
            return self._custom_checker(frames)
        raw_end = np.asarray(frames[-1]) if len(frames) else None
        if self._match_model is not None and self._w_refs:
            from .world.changes import extract_world_changes
            wb = extract_world_changes(frames, use_robot_mask=True, mask_model=self._mask_model)
            out = self._match_model(self._w_refs, wb)
            claims = []
            if out["flagged"]:
                for f in out["findings"]:
                    claims.append(dict(
                        kind=f["kind"],
                        type="failure",
                        box=f.get("box"),
                        text=f.get("detail", ""),
                        evidence=f"EventMatchNet m6 score={out['score']:.2f}",
                    ))
            return claims, (raw_end if raw_end is not None else wb["end_plate"])
        from . import teach
        s = teach.run_state(frames, fps=self.fps, mask_model=self._mask_model, fine=self.small_parts, align_model=self.model)
        claims = teach.check(
            self.model,
            s,
            small_parts=self.small_parts,
            ignore_distractors=self.ignore_distractors,
        )
        # Always display the real final camera frame so the main object is never hidden by robot-mask compositing
        return claims, (raw_end if raw_end is not None else s["end_img"])

    def process_cycle_sync(self, cycle: dict, source_label: str = "live") -> dict:
        """Inspect one completed cycle synchronously and update shift telemetry + logs."""
        with self._lock:
            self._checking = True
        t0 = time.perf_counter()
        try:
            claims, end_img = self._run_check(cycle["frames"])
        finally:
            with self._lock:
                self._checking = False
        check_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        failures = [c for c in claims if c.get("type", "failure") == "failure"]
        verdict = "FAIL" if failures else "PASS"
        ts_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

        with self._lock:
            self._cycle_seq += 1
            cid = self._cycle_seq
            self._total += 1
            if verdict == "PASS":
                self._passed += 1
            else:
                self._failed += 1
            self._dur_sum += float(cycle["duration_s"])
            for f in failures:
                k = str(f.get("kind", "DEFECT"))
                self._defect_counts[k] = self._defect_counts.get(k, 0) + 1

            ann_bgr = annotate_cycle_frame(end_img, claims, verdict, cid)
            ok, enc = cv2.imencode(".jpg", ann_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            jpg = enc.tobytes() if ok else b""
            self._snapshots[cid] = jpg
            if len(self._snapshots) > 50:
                oldest = min(self._snapshots)
                self._snapshots.pop(oldest, None)

            snap_file = None
            if self.out_dir is not None and jpg:
                snap_path = self.out_dir / f"cycle_{cid:04d}_{verdict}.jpg"
                snap_path.write_bytes(jpg)
                snap_file = str(snap_path)

            record = dict(
                station=self.station_name,
                cycle_id=cid,
                timestamp=ts_iso,
                source=source_label,
                verdict=verdict,
                failed=(verdict == "FAIL"),
                duration_s=cycle["duration_s"],
                check_ms=check_ms,
                n_failures=len(failures),
                claims=[
                    dict(
                        kind=c.get("kind"),
                        text=c.get("text"),
                        box=c.get("box"),
                        evidence=c.get("evidence"),
                        type=c.get("type", "failure"),
                    )
                    for c in claims
                ],
                snapshot_url=f"/api/snapshot/{cid}.jpg",
                snapshot_file=snap_file,
            )
            self._history.insert(0, record)
            if len(self._history) > 50:
                self._history = self._history[:50]

        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

        if self.webhook_url:
            _post_webhook(self.webhook_url, record, log=self._log)

        if self._log:
            kinds = ", ".join(c["kind"] for c in failures) if failures else "clean"
            self._log(
                f"[cycle #{cid:04d}] {verdict:4s} ({cycle['duration_s']:.1f}s cycle, {check_ms:.0f}ms check) "
                f"| {kinds} | yield {self._passed}/{self._total}"
            )
        return record

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._work_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            cycle, src = item
            try:
                self.process_cycle_sync(cycle, source_label=src)
            except Exception as e:
                if self._log:
                    self._log(f"[watch] check error: {e}")

    def status_dict(self) -> dict:
        with self._lock:
            yield_pct = round(100.0 * self._passed / self._total, 1) if self._total else 100.0
            avg_s = round(self._dur_sum / self._total, 2) if self._total else 0.0
            return dict(
                station=self.station_name,
                started_at=self._started_at,
                state="CHECKING" if self._checking else self._detector_state,
                motion=round(self._motion, 2),
                total=self._total,
                passed=self._passed,
                failed=self._failed,
                yield_pct=yield_pct,
                avg_cycle_s=avg_s,
                defect_counts=dict(sorted(self._defect_counts.items(), key=lambda kv: -kv[1])),
                last_cycle=self._history[0] if self._history else None,
                history=list(self._history[:25]),
            )

    def get_live_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def get_snapshot(self, cycle_id: int) -> bytes | None:
        with self._lock:
            return self._snapshots.get(int(cycle_id))


# ---------------------------------------------------------------- Operator HMI HTTP server
_HMI_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>diffvid watch — Live Workcell QA</title>
<style>
:root{--bg:#0d1016;--card:#151a24;--bdr:#242c3c;--fg:#e8edf5;--mut:#8d99ae;--ok:#22c55e;--bad:#ef4444;--warn:#f59e0b;--acc:#3b82f6}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;padding:16px}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px;flex-wrap:wrap}
h1{font-size:18px;font-weight:700;letter-spacing:.3px;display:flex;align-items:center;gap:10px}
.pill{padding:3px 10px;border-radius:999px;font-size:12px;font-weight:700;background:#1e293b;color:var(--mut);text-transform:uppercase}
.pill.ACTIVE{background:#1d4ed8;color:#fff}.pill.CHECKING{background:#b45309;color:#fff}.pill.IDLE{background:#1f2937;color:#9ca3af}
.btns{display:flex;gap:8px}
button{background:#1f2937;color:var(--fg);border:1px solid var(--bdr);padding:7px 13px;border-radius:8px;font-weight:600;cursor:pointer}
button:hover{border-color:var(--acc)}button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
.banner{padding:14px 18px;border-radius:12px;margin-bottom:14px;display:flex;justify-content:space-between;align-items:center;border:1px solid var(--bdr);background:var(--card)}
.banner.PASS{background:rgba(34,197,94,.14);border-color:var(--ok)}.banner.FAIL{background:rgba(239,68,68,.16);border-color:var(--bad)}
.verdict{font-size:26px;font-weight:800;letter-spacing:.5px}
.banner.PASS .verdict{color:var(--ok)}.banner.FAIL .verdict{color:var(--bad)}
.grid{display:grid;grid-template-columns:1.35fr 1fr;gap:14px}
@media(max-width:960px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--bdr);border-radius:12px;padding:14px}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.7px;color:var(--mut);margin-bottom:10px}
.stream-wrap{position:relative;border-radius:8px;overflow:hidden;background:#07090d;aspect-ratio:4/3;display:flex;align-items:center;justify-content:center}
.stream-wrap img{width:100%;height:100%;object-fit:contain}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:14px}
.kpi{background:var(--card);border:1px solid var(--bdr);border-radius:10px;padding:12px}
.kpi .v{font-size:24px;font-weight:800}.kpi .l{font-size:11px;color:var(--mut);text-transform:uppercase}
.bar-row{display:flex;align-items:center;gap:8px;margin-bottom:6px;font-size:12px}
.bar-bg{flex:1;height:8px;background:#0b0e14;border-radius:4px;overflow:hidden}
.bar-fg{height:100%;background:var(--bad);border-radius:4px}
.hist{max-height:360px;overflow:auto;display:flex;flex-direction:column;gap:6px}
.hrow{display:flex;align-items:center;justify-content:space-between;padding:8px 10px;border-radius:8px;background:#0f131b;border:1px solid var(--bdr);cursor:pointer;gap:8px}
.hrow:hover{border-color:var(--acc)}
.tag{padding:2px 8px;border-radius:6px;font-size:11px;font-weight:700}
.tag.PASS{background:rgba(34,197,94,.2);color:var(--ok)}.tag.FAIL{background:rgba(239,68,68,.2);color:var(--bad)}
.claims{margin-top:8px;font-size:12px;color:#cbd5e1}
.claims li{margin-left:16px;margin-bottom:3px}
</style></head><body>
<header>
  <h1><span id="station">Station</span> <span id="state" class="pill IDLE">IDLE</span></h1>
  <div class="btns">
    <button class="primary" onclick="fetch('/api/check-now',{method:'POST'})">Check Now</button>
    <button onclick="fetch('/api/reset',{method:'POST'}).then(poll)">Reset Shift</button>
  </div>
</header>
<div id="banner" class="banner">
  <div><div id="verdict" class="verdict">WAITING FOR CYCLE</div><div id="reason" style="color:var(--mut);font-size:13px">Monitoring fixed camera stream...</div></div>
  <div style="text-align:right;font-size:12px;color:var(--mut)">Motion: <strong id="mot">0.0</strong></div>
</div>
<div class="kpis">
  <div class="kpi"><div class="v" id="k_yield">100%</div><div class="l">Shift Yield</div></div>
  <div class="kpi"><div class="v" id="k_pass" style="color:var(--ok)">0</div><div class="l">Passed</div></div>
  <div class="kpi"><div class="v" id="k_fail" style="color:var(--bad)">0</div><div class="l">Failed</div></div>
  <div class="kpi"><div class="v" id="k_dur">0.0s</div><div class="l">Avg Cycle</div></div>
</div>
<div class="grid">
  <div class="card">
    <h2>Live Camera Feed</h2>
    <div class="stream-wrap"><img id="live" src="/stream.mjpg" alt="Live camera feed"></div>
  </div>
  <div class="card">
    <h2 id="snap_title">Last Checked Cycle</h2>
    <div class="stream-wrap"><img id="snap" alt="No cycle checked yet"></div>
    <ul id="claims" class="claims"></ul>
  </div>
</div>
<div class="grid" style="margin-top:14px">
  <div class="card"><h2>Cycle History (click to inspect)</h2><div id="hist" class="hist"></div></div>
  <div class="card"><h2>Defect Breakdown</h2><div id="defects" style="color:var(--mut);font-size:13px">No defects recorded yet.</div></div>
</div>
<script>
let selectedId = null;
function showCycle(c){
  if(!c) return;
  document.getElementById('snap_title').textContent = `Cycle #${c.cycle_id} — ${c.verdict} (${c.duration_s}s)`;
  document.getElementById('snap').src = c.snapshot_url + '?t=' + c.cycle_id;
  const ul = document.getElementById('claims');
  ul.innerHTML = (c.claims && c.claims.length)
    ? c.claims.map(x => `<li><strong>${x.kind}</strong>: ${x.text}</li>`).join('')
    : '<li style="color:var(--ok)">All regions match taught good runs.</li>';
}
async function poll(){
  try{
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('station').textContent = d.station;
    const sp = document.getElementById('state'); sp.textContent = d.state; sp.className = 'pill ' + d.state;
    document.getElementById('mot').textContent = d.motion.toFixed(1);
    document.getElementById('k_yield').textContent = d.yield_pct.toFixed(1) + '%';
    document.getElementById('k_pass').textContent = d.passed;
    document.getElementById('k_fail').textContent = d.failed;
    document.getElementById('k_dur').textContent = d.avg_cycle_s.toFixed(1) + 's';
    const b = document.getElementById('banner');
    if(d.last_cycle){
      const lc = d.last_cycle;
      b.className = 'banner ' + lc.verdict;
      document.getElementById('verdict').textContent = `CYCLE #${lc.cycle_id} — ${lc.verdict}`;
      const fails = lc.claims.filter(x => x.type === 'failure');
      document.getElementById('reason').textContent = fails.length ? fails.map(x => x.kind + ': ' + x.text).join(' | ') : 'All checks passed.';
      if(selectedId === null) showCycle(lc);
    }
    const h = document.getElementById('hist');
    h.innerHTML = d.history.map(c => `<div class="hrow" onclick="selectedId=${c.cycle_id};showCycle(${JSON.stringify(c).replace(/"/g,'&quot;')})">
      <span><strong>#${c.cycle_id}</strong> <span style="color:var(--mut)">${c.source}</span></span>
      <span><span style="color:var(--mut);margin-right:8px">${c.duration_s}s</span><span class="tag ${c.verdict}">${c.verdict}</span></span>
    </div>`).join('');
    const df = document.getElementById('defects');
    const entries = Object.entries(d.defect_counts || {});
    if(!entries.length){ df.innerHTML = '<div style="color:var(--mut)">No defects recorded yet.</div>'; }
    else {
      const mx = Math.max(...entries.map(e => e[1]));
      df.innerHTML = entries.map(([k,v]) => `<div class="bar-row"><span style="width:120px">${k}</span><div class="bar-bg"><div class="bar-fg" style="width:${(100*v/mx).toFixed(0)}%"></div></div><strong>${v}</strong></div>`).join('');
    }
  }catch(e){}
}
setInterval(poll, 750); poll();
</script></body></html>"""


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_hmi_server(session: WatchSession, host: str = "127.0.0.1", port: int = 8080) -> _ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/" or path == "/index.html":
                self._send(200, _HMI_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._send(200, json.dumps(session.status_dict()).encode("utf-8"), "application/json")
            elif path.startswith("/api/snapshot/") and path.endswith(".jpg"):
                try:
                    cid = int(path[len("/api/snapshot/"):-4])
                except ValueError:
                    self._send(400, b"bad id", "text/plain")
                    return
                jpg = session.get_snapshot(cid)
                if jpg:
                    self._send(200, jpg, "image/jpeg")
                else:
                    self._send(404, b"not found", "text/plain")
            elif path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while not session._stop_event.is_set():
                        jpg = session.get_live_jpeg()
                        if jpg:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode()
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                            self.wfile.flush()
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/check-now":
                session.request_manual_check()
                self._send(200, b'{"ok":true}', "application/json")
            elif path == "/api/reset":
                session.reset_shift()
                self._send(200, b'{"ok":true}', "application/json")
            else:
                self._send(404, b"not found", "text/plain")

    srv = _ThreadingHTTPServer((host, int(port)), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


# ---------------------------------------------------------------- frame sources & CLI
def _is_live_cam(src: str) -> bool:
    return src.isdigit() or src.startswith(("rtsp://", "http://", "https://"))


def _stream_live_capture(src: str, session: WatchSession, det: CycleDetector, fps: float) -> None:
    cap_src = int(src) if src.isdigit() else src
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera/stream source: {src}")
    period = 1.0 / max(fps, 1.0)
    try:
        while not session._stop_event.is_set():
            t0 = time.perf_counter()
            ok, bgr = cap.read()
            if not ok or bgr is None:
                time.sleep(0.05)
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            cyc = det.push(rgb)
            if session.pop_manual_check():
                cyc = det.flush() or dict(
                    frames=np.stack([rgb, rgb], axis=0),
                    start_ts=time.time(),
                    end_ts=time.time(),
                    duration_s=0.1,
                )
            session.update_live_frame(rgb, det.state, det.last_motion)
            if cyc is not None:
                session.submit_cycle(cyc, source_label=f"cam:{src}")
            dt = time.perf_counter() - t0
            if dt < period:
                time.sleep(period - dt)
    finally:
        cap.release()


def _stream_recorded_runs(
    specs: list[str],
    session: WatchSession,
    det: CycleDetector,
    fps: float,
    cam: str | None,
    speed: float,
    loop: bool,
) -> None:
    """Replay pre-segmented recorded videos / LeRobot episodes live to the HMI.

    Each recorded clip is streamed frame-by-frame to the MJPEG feed (showing real motion
    telemetry) and submitted once as a complete cycle when the clip ends, so slow
    multi-step industrial arms (e.g. 35s UR5e sorting) are never chopped mid-cycle.
    """
    from .core import load_run
    period = 1.0 / max(fps * max(speed, 0.1), 0.5)
    while not session._stop_event.is_set():
        for spec in specs:
            if session._stop_event.is_set():
                break
            frames = load_run(spec, fps=fps, cam=cam or "side")
            det.reset()
            prev_g = None
            t_start = time.time()
            for f in frames:
                if session._stop_event.is_set():
                    break
                rgb = np.asarray(f)
                g = _to_small_gray(rgb)
                mot = _frame_motion(prev_g, g) if prev_g is not None else 0.0
                prev_g = g
                session.update_live_frame(rgb, "ACTIVE", mot)
                time.sleep(period)
            if len(frames) >= 2 and not session._stop_event.is_set():
                session.update_live_frame(np.asarray(frames[-1]), "SETTLED", 0.0)
                dur = round(len(frames) / max(fps, 1.0), 2)
                session.submit_cycle(
                    dict(frames=np.asarray(frames), start_ts=t_start, end_ts=time.time(), duration_s=dur),
                    source_label=str(spec),
                )
            session.wait_idle(timeout=60.0)
            if len(frames):
                session.update_live_frame(np.asarray(frames[-1]), "IDLE", 0.0)
            time.sleep(min(1.5, 1.5 / max(speed, 0.5)))
        if not loop:
            break


def main_watch(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="diffvid watch",
        description="Live fixed-camera workcell QA & cycle monitor with web dashboard and webhook alerts.",
    )
    ap.add_argument("model", help="path to taught .teach file")
    ap.add_argument("--source", required=True, help="webcam index (0), RTSP URL, MP4/folder, or HF LeRobot repo")
    ap.add_argument("--cam", default=None, help="camera name for LeRobot datasets (auto if omitted)")
    ap.add_argument("--episodes", default="0-4", help="episode range for LeRobot replay (default: 0-4)")
    ap.add_argument("--station", default="Workcell 1", help="station name shown in HMI & logs")
    ap.add_argument("--host", default="127.0.0.1", help="HMI bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="HMI HTTP port (default: 8080, 0 = disable server)")
    ap.add_argument("--out", type=Path, default=None, help="output dir for events.jsonl & cycle snapshots")
    ap.add_argument("--webhook", default=None, help="optional HTTP POST webhook URL for PASS/FAIL JSON alerts")
    ap.add_argument("--fps", type=float, default=10.0, help="processing FPS (default: 10)")
    ap.add_argument("--motion-thr", type=float, default=3.2, help="motion threshold for cycle start/settle")
    ap.add_argument("--settle-sec", type=float, default=1.5, help="still seconds to declare cycle finished")
    ap.add_argument("--min-cycle-sec", type=float, default=1.5, help="minimum active cycle length (seconds)")
    ap.add_argument("--small-parts", action="store_true", help="enable fine-grid small-part checking")
    ap.add_argument("--ignore-distractors", action="store_true", help="ignore unchanged non-task tabletop distractors")
    ap.add_argument("--mask-model", default=None, help="trained RobotMaskNet (m5) checkpoint for fast robot cut-out")
    ap.add_argument("--match-model", default=None, help="trained EventMatchNet (m6) checkpoint for sub-second QA")
    ap.add_argument("--match-thr", type=float, default=0.50, help="EventMatchNet failure threshold (default: 0.50)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier for recorded sources")
    ap.add_argument("--loop", action="store_true", help="loop recorded sources continuously")
    args = ap.parse_args(argv)

    from . import teach
    from .cli import _spot
    model = teach.load(args.model)
    mm = None
    if args.mask_model:
        print(f"[watch] loading trained RobotMaskNet (m5): {args.mask_model}", flush=True)
        mm = _spot().mask_model(args.mask_model)
    mtm, w_refs = None, None
    if args.match_model:
        from .core import load_run
        from .world.changes import extract_world_changes
        print(f"[watch] loading trained EventMatchNet (m6): {args.match_model}", flush=True)
        mtm = _spot().match_model(args.match_model, thr=args.match_thr)
        ref_specs = model.get("meta", {}).get("runs") or []
        if not ref_specs:
            raise SystemExit("[watch] --match-model requires model['meta']['runs'] reference paths in the .teach file.")
        t_ref = time.perf_counter()
        ref_cam = args.cam or model.get("meta", {}).get("cam") or "side"
        w_refs = [
            extract_world_changes(load_run(r, fps=args.fps, cam=ref_cam), use_robot_mask=True, mask_model=mm)
            for r in ref_specs
        ]
        print(f"[watch] encoded {len(w_refs)} reference run(s) for m6 in {time.perf_counter() - t_ref:.2f}s", flush=True)

    session = WatchSession(
        model=model,
        station_name=args.station,
        fps=args.fps,
        small_parts=args.small_parts,
        ignore_distractors=args.ignore_distractors,
        out_dir=args.out,
        webhook_url=args.webhook,
        mask_model=mm,
        match_model=mtm,
        w_refs=w_refs,
    )
    det = CycleDetector(
        fps=args.fps,
        motion_thr=args.motion_thr,
        settle_sec=args.settle_sec,
        min_cycle_sec=args.min_cycle_sec,
    )

    srv = None
    if args.port > 0:
        srv = start_hmi_server(session, host=args.host, port=args.port)
        print(f"[watch] Operator HMI live at http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)

    try:
        if _is_live_cam(args.source):
            print(f"[watch] streaming live camera: {args.source}", flush=True)
            _stream_live_capture(args.source, session, det, fps=args.fps)
        else:
            specs = teach.expand_runs([args.source], episodes=args.episodes)
            print(f"[watch] streaming {len(specs)} recorded run(s) from {args.source} (speed={args.speed}x)", flush=True)
            _stream_recorded_runs(specs, session, det, fps=args.fps, cam=args.cam, speed=args.speed, loop=args.loop)
            session.wait_idle(timeout=60.0)
            st = session.status_dict()
            print(
                f"[watch] finished: {st['passed']}/{st['total']} passed ({st['yield_pct']:.1f}% yield, "
                f"avg {st['avg_cycle_s']:.1f}s)",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\n[watch] stopped by user.", flush=True)
    finally:
        session.stop()
        if srv is not None:
            srv.shutdown()
    return 0
