"""ComfyUI-runbare: Open-source ComfyUI acceleration & local LLM nodes for runbare."""

from .backend import install_auto_accelerate_hook
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .scheduler import install_auto_yield_hook, start_idle_watchdog

# Automatically start cooperative queue heartbeats, step-boundary yielding,
# global BF16 RMSNorm acceleration, and idle/benchmark VRAM eviction inside ComfyUI.
try:
    import comfy.model_management  # type: ignore  # noqa: F401

    start_idle_watchdog()
    install_auto_yield_hook()
    install_auto_accelerate_hook()
except Exception:
    pass

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
