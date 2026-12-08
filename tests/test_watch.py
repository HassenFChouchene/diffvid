"""Unit tests for rollout-diff watch: CycleDetector, WatchSession, JSONL audit log, webhook, and HMI server."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from rollout_diff import watch as W


def _solid(val: int, h: int = 96, w: int = 128) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def test_cycle_detector_segments_idle_active_settled():
    det = W.CycleDetector(fps=10.0, motion_thr=3.0, start_sec=0.2, settle_sec=0.5, min_cycle_sec=0.5, preroll_sec=0.2)
    emitted = []

    # 1) 5 idle frames -> stays IDLE
    for _ in range(5):
        assert det.push(_solid(40)) is None
    assert det.state == "IDLE"

    # 2) 8 moving frames -> transitions to ACTIVE
    for i in range(8):
        out = det.push(_solid(40 + (i % 2) * 50))
        assert out is None
    assert det.state == "ACTIVE"

    # 3) 6 still frames -> settles and emits 1 completed cycle
    for _ in range(6):
        c = det.push(_solid(120))
        if c is not None:
            emitted.append(c)
    assert len(emitted) == 1
    assert det.state == "IDLE"
    assert emitted[0]["frames"].shape[0] >= 10
    assert emitted[0]["duration_s"] >= 0.5


def test_watch_session_jsonl_snapshots_webhook_and_hmi(tmp_path):
    # Start a local mock webhook receiver
    received = []

    class HookHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(n).decode("utf-8")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    hook_srv = HTTPServer(("127.0.0.1", 0), HookHandler)
    hook_port = hook_srv.server_address[1]
    threading.Thread(target=hook_srv.serve_forever, daemon=True).start()

    calls = {"n": 0}

    def fake_checker(frames: np.ndarray):
        calls["n"] += 1
        end_img = frames[-1]
        if calls["n"] == 1:
            return [], end_img
        return [
            dict(
                kind="INCOMPLETE",
                text="region 1 stayed empty",
                box=[0.2, 0.2, 0.6, 0.6],
                evidence="0 changed cells",
                type="failure",
            )
        ], end_img

    session = W.WatchSession(
        model={},
        station_name="Test Cell A",
        fps=10.0,
        out_dir=tmp_path,
        webhook_url=f"http://127.0.0.1:{hook_port}/hook",
        checker=fake_checker,
        log=None,
    )
    hmi = W.start_hmi_server(session, host="127.0.0.1", port=0)
    hmi_port = hmi.server_address[1]
    try:
        session.update_live_frame(_solid(100), "IDLE", 0.5)
        cyc = dict(frames=np.stack([_solid(80), _solid(120)], axis=0), start_ts=0.0, end_ts=2.0, duration_s=2.0)

        r1 = session.process_cycle_sync(cyc, source_label="ep0")
        r2 = session.process_cycle_sync(cyc, source_label="ep1")
        assert r1["verdict"] == "PASS" and r2["verdict"] == "FAIL"

        # Wait briefly for async webhook threads
        for _ in range(40):
            if len(received) >= 2:
                break
            time.sleep(0.05)
        assert len(received) == 2
        assert [x["verdict"] for x in sorted(received, key=lambda r: r["cycle_id"])] == ["PASS", "FAIL"]

        # Verify JSONL audit log & saved snapshots on disk
        lines = [json.loads(l) for l in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 2 and lines[1]["n_failures"] == 1
        assert (tmp_path / "cycle_0001_PASS.jpg").is_file()
        assert (tmp_path / "cycle_0002_FAIL.jpg").is_file()

        # Probe HMI HTML + /api/status + /api/snapshot/2.jpg + /api/reset
        html = urllib.request.urlopen(f"http://127.0.0.1:{hmi_port}/", timeout=3).read().decode("utf-8")
        assert "rollout-diff watch" in html and "Shift Yield" in html

        st = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{hmi_port}/api/status", timeout=3).read())
        assert st["station"] == "Test Cell A"
        assert st["total"] == 2 and st["passed"] == 1 and st["failed"] == 1
        assert st["yield_pct"] == 50.0
        assert st["defect_counts"] == {"INCOMPLETE": 1}

        snap = urllib.request.urlopen(f"http://127.0.0.1:{hmi_port}/api/snapshot/2.jpg", timeout=3).read()
        assert snap[:2] == b"\xff\xd8"  # valid JPEG

        req = urllib.request.Request(f"http://127.0.0.1:{hmi_port}/api/reset", method="POST")
        urllib.request.urlopen(req, timeout=3).read()
        st2 = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{hmi_port}/api/status", timeout=3).read())
        assert st2["total"] == 0
    finally:
        session.stop()
        hmi.shutdown()
        hook_srv.shutdown()
