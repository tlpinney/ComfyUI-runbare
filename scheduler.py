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

import json
import os
import time
import urllib.error
import urllib.request
from typing import Callable, Optional


def default_unload_comfy_vram() -> None:
    """Unload all ComfyUI models and flush CUDA cache when running inside ComfyUI."""
    try:
        import comfy.model_management as mm  # type: ignore

        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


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
