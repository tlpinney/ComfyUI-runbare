"""Cooperative step-boundary yielding & VRAM eviction for ComfyUI batch jobs.

Coordinates with `bared`'s 3-mode GPU scheduler (`benchmark` > `streaming` > `batch`):
  - `streaming` mode (interactive chat/coding turn): pauses cleanly between
    denoising steps while keeping ComfyUI weights warm in VRAM for instant resume.
  - `benchmark` mode (exclusive single-job lease): pauses AND unloads ComfyUI
    models from VRAM (`unload_all_models` + `soft_empty_cache`) so benchmarks
    get 100% exclusive GPU compute and clean unified memory.
  - `batch` / `idle` mode: runs at full speed.
"""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Optional

logger = logging.getLogger("ComfyUI-runbare.scheduler")


def _malloc_trim() -> None:
    """Ask glibc to return freed heap arenas to Linux (crucial on unified memory)."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


def default_unload_comfy_vram() -> None:
    """Unload all ComfyUI models, flush CUDA cache, and trim host arenas."""
    try:
        import comfy.model_management as mm  # type: ignore

        mm.unload_all_models()
        if hasattr(mm, "cleanup_models_gc"):
            mm.cleanup_models_gc()
        mm.soft_empty_cache()
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass
    _malloc_trim()


class RunbareBatchGuard:
    """Step-boundary cooperative yield guard talking to `bared`."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        worker_id: Optional[str] = None,
        poll_interval: float = 0.25,
        http_timeout: float = 1.0,
        unload_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        raw = base_url or os.environ.get("RUNBARE_BASE_URL", "http://127.0.0.1:8080")
        self.base_url = raw.rstrip("/").removesuffix("/v1")
        self.worker_id = worker_id or f"comfyui-{os.getpid()}"
        self.poll_interval = max(0.05, float(poll_interval))
        self.http_timeout = max(0.2, float(http_timeout))
        self.unload_fn = unload_fn or default_unload_comfy_vram
        self.yield_count = 0
        self.unload_count = 0

    def get_status(self) -> Optional[dict]:
        url = f"{self.base_url}/v1/scheduler/status"
        try:
            with urllib.request.urlopen(url, timeout=self.http_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            # Never break ComfyUI if bared is not running
            return None

    def heartbeat(self, state: str, detail: str = "") -> None:
        url = f"{self.base_url}/v1/scheduler/heartbeat"
        payload = json.dumps(
            {
                "worker_id": self.worker_id,
                "kind": "comfyui",
                "state": state,
                "detail": detail,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.http_timeout):
                pass
        except Exception:
            pass

    def check_and_yield(self, detail: str = "", max_wait_secs: float = 3600.0) -> str:
        """Check scheduler status at a step boundary; block while yielded.

        Returns the final action taken: `"proceed"`, `"yielded"`, or `"unloaded"`.
        """
        st = self.get_status()
        if not st or not st.get("should_yield_batch", False):
            self.heartbeat("running", detail)
            return "proceed"

        did_unload = False
        self.yield_count += 1
        deadline = time.monotonic() + max_wait_secs

        while True:
            if st.get("should_unload_batch_vram", False) and not did_unload:
                self.unload_fn()
                self.unload_count += 1
                did_unload = True
            self.heartbeat("unloaded" if did_unload else "yielded", detail)

            if time.monotonic() >= deadline:
                break
            time.sleep(self.poll_interval)
            st = self.get_status()
            if not st or not st.get("should_yield_batch", False):
                break

        self.heartbeat("running", detail)
        return "unloaded" if did_unload else "yielded"


_WATCHDOG_LOCK = threading.Lock()
_WATCHDOG_STARTED = False


def _comfy_is_busy() -> bool:
    """Return True if ComfyUI currently has a running or queued prompt."""
    try:
        import server  # type: ignore

        ps = getattr(server, "PromptServer", None)
        inst = getattr(ps, "instance", None) if ps is not None else None
        pq = getattr(inst, "prompt_queue", None) if inst is not None else None
        if pq is not None:
            running, pending = pq.get_current_queue()
            return bool(running or pending)
    except Exception:
        pass
    return False


def _comfy_has_loaded_models() -> bool:
    try:
        import comfy.model_management as mm  # type: ignore

        return bool(getattr(mm, "current_loaded_models", None))
    except Exception:
        return False


def start_idle_watchdog(
    base_url: Optional[str] = None,
    idle_unload_secs: Optional[float] = None,
    poll_secs: float = 2.0,
) -> bool:
    """Start a single background thread that coordinates idle/benchmark VRAM eviction with bared.

    Disabled if `RUNBARE_IDLE_WATCHDOG=0`. Default idle unload is 300s (`RUNBARE_IDLE_UNLOAD_SECS`).
    """
    global _WATCHDOG_STARTED
    if os.environ.get("RUNBARE_IDLE_WATCHDOG", "1").strip() in ("0", "false", "no"):
        return False
    with _WATCHDOG_LOCK:
        if _WATCHDOG_STARTED:
            return False
        _WATCHDOG_STARTED = True

    unload_after = (
        float(idle_unload_secs)
        if idle_unload_secs is not None
        else float(os.environ.get("RUNBARE_IDLE_UNLOAD_SECS", "300"))
    )
    guard = RunbareBatchGuard(base_url=base_url)

    def _loop() -> None:
        last_busy = time.monotonic()
        unloaded = False
        while True:
            try:
                busy = _comfy_is_busy()
                has_models = _comfy_has_loaded_models()
                now = time.monotonic()
                if busy:
                    last_busy = now
                    unloaded = False
                    guard.heartbeat("running", "comfyui_queue_active")
                else:
                    st = guard.get_status()
                    want_bench_evict = bool(st and st.get("should_unload_batch_vram", False))
                    idle_expired = unload_after > 0 and (now - last_busy) >= unload_after
                    if (want_bench_evict or idle_expired) and (has_models or not unloaded):
                        reason = "benchmark_mode" if want_bench_evict else f"idle_{int(now - last_busy)}s"
                        logger.info("[ComfyUI-runbare] Evicting ComfyUI VRAM (%s)", reason)
                        default_unload_comfy_vram()
                        unloaded = True
                        guard.heartbeat("unloaded", reason)
                    else:
                        guard.heartbeat("unloaded" if unloaded else "idle", "comfyui_idle")
            except Exception:
                pass
            time.sleep(poll_secs)

    t = threading.Thread(target=_loop, name="runbare-comfy-watchdog", daemon=True)
    t.start()
    return True
