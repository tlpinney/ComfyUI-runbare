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
    """Unload all ComfyUI models, flush CUDA cache, and trim host arenas.

    NOTE: This must only be called from ComfyUI's prompt worker thread (under
    ``torch.inference_mode()``), e.g. from ``RunbareBatchGuard.check_and_yield``
    during a step-boundary yield. Background threads such as the idle watchdog
    must use :func:`request_prompt_thread_unload` so ComfyUI executes the unload
    and ``PromptExecutor.reset()`` on its own prompt thread.
    """
    ctx = None
    try:
        import torch

        ctx = torch.inference_mode()
        ctx.__enter__()
    except Exception:
        ctx = None
    try:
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
    finally:
        if ctx is not None:
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass
    _malloc_trim()


def request_prompt_thread_unload(
    comfy_url: Optional[str] = None,
    wait_timeout: float = 10.0,
    http_timeout: float = 2.0,
) -> bool:
    """Request ComfyUI to unload models and clear caches on its prompt thread.

    Uses ``PromptServer.instance.prompt_queue.set_flag(...)`` (the exact same
    mechanism as ``POST /free`` with ``unload_models=True, free_memory=True``),
    falling back to an HTTP ``POST /free`` if the in-process queue handle is
    unavailable. Running the unload on ComfyUI's prompt worker thread avoids
    cross-thread ``torch.inference_mode()`` tensor corruption (such as
    ``RuntimeError: Cannot set version_counter for inference tensor`` on
    subsequent QwenImage reloads) and properly calls ``PromptExecutor.reset()``.
    """
    if _comfy_is_busy():
        return False

    dispatched = False
    try:
        import server  # type: ignore

        ps = getattr(server, "PromptServer", None)
        inst = getattr(ps, "instance", None) if ps is not None else None
        pq = getattr(inst, "prompt_queue", None) if inst is not None else None
        if pq is not None and hasattr(pq, "set_flag"):
            pq.set_flag("unload_models", True)
            pq.set_flag("free_memory", True)
            dispatched = True
    except Exception:
        pass

    if not dispatched:
        base = (comfy_url or os.environ.get("RUNBARE_COMFY_URL", "http://127.0.0.1:8188")).rstrip("/")
        payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/free",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=http_timeout) as resp:
                dispatched = 200 <= getattr(resp, "status", 200) < 300
        except Exception as exc:
            logger.warning("[ComfyUI-runbare] Failed to dispatch prompt-thread unload: %s", exc)
            return False

    deadline = time.monotonic() + max(0.0, float(wait_timeout))
    while time.monotonic() < deadline:
        if _comfy_is_busy() or not _comfy_has_loaded_models():
            break
        time.sleep(0.1)

    if not _comfy_is_busy():
        _malloc_trim()
    return True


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
    """Start a single background thread that coordinates queue heartbeats and
    idle/benchmark VRAM eviction with bared.

    - `RUNBARE_SCHEDULER_ENABLED=0` disables the background thread completely.
    - `RUNBARE_IDLE_WATCHDOG=0` or `RUNBARE_IDLE_UNLOAD_SECS=0` disables ComfyUI's
      internal idle VRAM unload (e.g. when `bared` manages process shutdown), while
      keeping queue `running`/`idle` heartbeats and `benchmark` VRAM eviction active.
    """
    global _WATCHDOG_STARTED
    if os.environ.get("RUNBARE_SCHEDULER_ENABLED", "1").strip().lower() in ("0", "false", "no"):
        return False
    with _WATCHDOG_LOCK:
        if _WATCHDOG_STARTED:
            return False
        _WATCHDOG_STARTED = True

    idle_watchdog_disabled = os.environ.get("RUNBARE_IDLE_WATCHDOG", "1").strip().lower() in (
        "0",
        "false",
        "no",
    )
    if idle_unload_secs is not None:
        unload_after = float(idle_unload_secs)
    elif idle_watchdog_disabled:
        unload_after = 0.0
    else:
        unload_after = float(os.environ.get("RUNBARE_IDLE_UNLOAD_SECS", "300"))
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
                        logger.info("[ComfyUI-runbare] Evicting ComfyUI VRAM via prompt thread (%s)", reason)
                        if request_prompt_thread_unload():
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


_AUTO_YIELD_LOCK = threading.Lock()
_AUTO_YIELD_INSTALLED = False


def install_auto_yield_hook(
    base_url: Optional[str] = None,
    sample_module: Optional[object] = None,
    guard: Optional[RunbareBatchGuard] = None,
) -> bool:
    """Wrap ComfyUI's `comfy.sample.sample` and `sample_custom` so every workflow
    automatically reports `batch` mode to `bared` and yields cleanly between
    denoising steps when interactive streaming or benchmark leases arrive.

    Enabled by default (`RUNBARE_AUTO_YIELD=1`).
    """
    global _AUTO_YIELD_INSTALLED
    if sample_module is None:
        if os.environ.get("RUNBARE_AUTO_YIELD", "1").strip().lower() in ("0", "false", "no"):
            return False
        with _AUTO_YIELD_LOCK:
            if _AUTO_YIELD_INSTALLED:
                return False
            try:
                import comfy.sample as _cs  # type: ignore
            except Exception:
                return False
            sample_module = _cs
            _AUTO_YIELD_INSTALLED = True

    active_guard = guard or RunbareBatchGuard(base_url=base_url)

    def _wrap_sampler(orig_fn):
        if getattr(orig_fn, "_runbare_auto_yield", False):
            return orig_fn

        def _wrapped(*args, **kwargs):
            active_guard.check_and_yield("sample_start")
            orig_cb = kwargs.get("callback")

            def _cb(step, x0, x, total_steps):
                active_guard.check_and_yield(f"step={step + 1}/{total_steps}")
                if orig_cb is not None:
                    return orig_cb(step, x0, x, total_steps)
                return None

            kwargs["callback"] = _cb
            try:
                return orig_fn(*args, **kwargs)
            finally:
                active_guard.heartbeat(
                    "running" if _comfy_is_busy() else "idle",
                    "sample_done",
                )

        _wrapped._runbare_auto_yield = True  # type: ignore[attr-defined]
        return _wrapped

    patched_any = False
    for fn_name in ("sample", "sample_custom"):
        fn = getattr(sample_module, fn_name, None)
        if callable(fn):
            setattr(sample_module, fn_name, _wrap_sampler(fn))
            patched_any = True
    if patched_any:
        logger.info("[ComfyUI-runbare] Installed global step-boundary auto-yield hook")
    return patched_any
