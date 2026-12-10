"""Unit tests for RunbareBatchGuard cooperative yielding & VRAM unloading."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from scheduler import RunbareBatchGuard, install_auto_yield_hook


class _MockBaredState:
    def __init__(self) -> None:
        self.status = {
            "active_mode": "idle",
            "should_yield_batch": False,
            "should_unload_batch_vram": False,
        }
        self.heartbeats: list[dict] = []


def _start_mock_server(state: _MockBaredState):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/scheduler/status":
                body = json.dumps(state.status).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n else b"{}"
            state.heartbeats.append(json.loads(raw.decode("utf-8")))
            body = json.dumps(state.status).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def test_streaming_yields_without_unloading_vram():
    state = _MockBaredState()
    state.status = {
        "active_mode": "streaming",
        "should_yield_batch": True,
        "should_unload_batch_vram": False,
    }
    srv, url = _start_mock_server(state)
    unloaded = []
    guard = RunbareBatchGuard(
        base_url=url, worker_id="comfy-test", poll_interval=0.05, unload_fn=lambda: unloaded.append(1)
    )

    def release_later():
        time.sleep(0.12)
        state.status["should_yield_batch"] = False
        state.status["active_mode"] = "idle"

    threading.Thread(target=release_later, daemon=True).start()
    action = guard.check_and_yield("step=3")
    srv.shutdown()

    assert action == "yielded"
    assert len(unloaded) == 0
    assert any(h["state"] == "yielded" for h in state.heartbeats)
    assert state.heartbeats[-1]["state"] == "running"


def test_benchmark_yields_and_unloads_vram_once():
    state = _MockBaredState()
    state.status = {
        "active_mode": "benchmark",
        "should_yield_batch": True,
        "should_unload_batch_vram": True,
    }
    srv, url = _start_mock_server(state)
    unloaded = []
    guard = RunbareBatchGuard(
        base_url=url, worker_id="comfy-test", poll_interval=0.05, unload_fn=lambda: unloaded.append(1)
    )

    def release_later():
        time.sleep(0.15)
        state.status["should_yield_batch"] = False
        state.status["should_unload_batch_vram"] = False
        state.status["active_mode"] = "idle"

    threading.Thread(target=release_later, daemon=True).start()
    action = guard.check_and_yield("step=7")
    srv.shutdown()

    assert action == "unloaded"
    assert len(unloaded) == 1
    assert any(h["state"] == "unloaded" for h in state.heartbeats)
    assert state.heartbeats[-1]["state"] == "running"


def test_auto_yield_hook_wraps_sample_and_preserves_callback():
    state = _MockBaredState()
    srv, url = _start_mock_server(state)
    guard = RunbareBatchGuard(base_url=url, worker_id="comfy-auto", poll_interval=0.05)

    class _FakeSampleModule:
        @staticmethod
        def sample(steps=3, callback=None):
            for i in range(steps):
                if callback:
                    callback(i, None, None, steps)
            return "latent"

    mod = _FakeSampleModule()
    assert install_auto_yield_hook(sample_module=mod, guard=guard) is True

    seen_steps = []
    def user_cb(step, x0, x, total):
        seen_steps.append((step, total))
        if step == 0:
            # Simulate streaming turn arriving mid-generation
            state.status["should_yield_batch"] = True
            state.status["active_mode"] = "streaming"
            def _release():
                time.sleep(0.1)
                state.status["should_yield_batch"] = False
                state.status["active_mode"] = "idle"
            threading.Thread(target=_release, daemon=True).start()

    res = mod.sample(steps=3, callback=user_cb)
    srv.shutdown()

    assert res == "latent"
    assert seen_steps == [(0, 3), (1, 3), (2, 3)]
    assert guard.yield_count == 1
    assert any(h["state"] == "running" and h["detail"] == "sample_start" for h in state.heartbeats)
    assert any(h["state"] == "yielded" and h["detail"] == "step=2/3" for h in state.heartbeats)
    assert state.heartbeats[-1]["detail"] == "sample_done"


if __name__ == "__main__":
    test_streaming_yields_without_unloading_vram()
    test_benchmark_yields_and_unloads_vram_once()
    test_auto_yield_hook_wraps_sample_and_preserves_callback()
    print("PASS: ComfyUI-runbare scheduler tests")
