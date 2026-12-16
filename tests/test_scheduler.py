"""Unit tests for RunbareBatchGuard cooperative yielding & VRAM unloading."""

from __future__ import annotations

import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import scheduler
from scheduler import RunbareBatchGuard, install_auto_yield_hook, request_prompt_thread_unload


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


def test_prompt_thread_unload_uses_prompt_queue_flags():
    flags: list[tuple[str, bool]] = []

    class _FakeQueue:
        def get_current_queue(self):
            return ([], [])

        def set_flag(self, name, value):
            flags.append((name, value))

    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(prompt_queue=_FakeQueue())
    )
    prev = sys.modules.get("server")
    sys.modules["server"] = fake_server
    try:
        assert request_prompt_thread_unload(wait_timeout=0.05) is True
    finally:
        if prev is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = prev

    assert ("unload_models", True) in flags
    assert ("free_memory", True) in flags


def test_prompt_thread_unload_http_free_fallback():
    seen: list[tuple[str, dict]] = []

    class FreeHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n else b"{}"
            seen.append((self.path, json.loads(raw.decode("utf-8"))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), FreeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    prev = sys.modules.pop("server", None)
    try:
        ok = request_prompt_thread_unload(
            comfy_url=f"http://127.0.0.1:{port}", wait_timeout=0.05
        )
    finally:
        srv.shutdown()
        if prev is not None:
            sys.modules["server"] = prev

    assert ok is True
    assert seen == [("/free", {"unload_models": True, "free_memory": True})]


def test_prompt_thread_unload_skips_when_busy():
    flags: list[tuple[str, bool]] = []

    class _BusyQueue:
        def get_current_queue(self):
            return ([("running-job",)], [])

        def set_flag(self, name, value):
            flags.append((name, value))

    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(prompt_queue=_BusyQueue())
    )
    prev = sys.modules.get("server")
    sys.modules["server"] = fake_server
    try:
        assert request_prompt_thread_unload(wait_timeout=0.05) is False
    finally:
        if prev is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = prev

    assert flags == []


if __name__ == "__main__":
    test_streaming_yields_without_unloading_vram()
    test_benchmark_yields_and_unloads_vram_once()
    test_auto_yield_hook_wraps_sample_and_preserves_callback()
    test_prompt_thread_unload_uses_prompt_queue_flags()
    test_prompt_thread_unload_http_free_fallback()
    test_prompt_thread_unload_skips_when_busy()
    print("PASS: ComfyUI-runbare scheduler tests")
