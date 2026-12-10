"""ComfyUI-runbare: Open-source ComfyUI acceleration & local LLM nodes for runbare."""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .scheduler import start_idle_watchdog

# Automatically start cooperative idle + benchmark VRAM eviction when loaded inside ComfyUI.
try:
    import comfy.model_management  # type: ignore  # noqa: F401

    start_idle_watchdog()
except Exception:
    pass

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
