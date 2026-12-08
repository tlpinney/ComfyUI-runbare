"""ComfyUI nodes for runbare acceleration and local/remote bared LLM integration."""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any

import torch
import torch.nn as nn

from .backend import BACKEND

logger = logging.getLogger("ComfyUI-runbare")


def _patch_fp8_linears_and_norms(root: nn.Module, use_fp8: bool, use_rmsnorm: bool) -> int:
    """Wrap eligible FP8 Linear and RMSNorm modules in-place on a cloned ModelPatcher."""
    patched = 0
    for module in root.modules():
        if use_fp8 and isinstance(module, nn.Linear):
            w = getattr(module, "weight", None)
            if isinstance(w, torch.Tensor) and w.dtype == torch.float8_e4m3fn and not getattr(module, "_runbare_patched", False):
                w_scale = getattr(module, "scale_weight", None)
                if w_scale is None:
                    w_scale = torch.tensor([1.0], device=w.device, dtype=torch.float32)

                def _make_fp8_forward(mod: nn.Linear, sc: torch.Tensor):
                    def _fwd(x: torch.Tensor) -> torch.Tensor:
                        return BACKEND.fp8_linear(x, mod.weight, sc, mod.bias)
                    return _fwd

                module.forward = _make_fp8_forward(module, w_scale)  # type: ignore[method-assign]
                module._runbare_patched = True  # type: ignore[attr-defined]
                patched += 1
        elif use_rmsnorm and module.__class__.__name__ == "RMSNorm":
            w = getattr(module, "weight", None)
            eps = float(getattr(module, "eps", 1e-6))
            if isinstance(w, torch.Tensor) and not getattr(module, "_runbare_patched", False):
                def _make_rms_forward(mod: nn.Module, e: float):
                    def _fwd(x: torch.Tensor) -> torch.Tensor:
                        return BACKEND.rmsnorm(x, mod.weight, e)
                    return _fwd

                module.forward = _make_rms_forward(module, eps)  # type: ignore[method-assign]
                module._runbare_patched = True  # type: ignore[attr-defined]
                patched += 1
    return patched


class RunbareAccelerateModel:
    """Drop between UNETLoader and KSampler to enable runbare FP8/RMSNorm acceleration."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "fp8_tensor_cores": ("BOOLEAN", {"default": True}),
                "fused_rmsnorm": ("BOOLEAN", {"default": True}),
                "torch_compile": (["none", "default", "reduce-overhead"], {"default": "none"}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "accelerate"
    CATEGORY = "runbare/acceleration"

    def accelerate(
        self,
        model: Any,
        fp8_tensor_cores: bool = True,
        fused_rmsnorm: bool = True,
        torch_compile: str = "none",
    ) -> tuple[Any]:
        cloned = model.clone()
        diff_model = getattr(getattr(cloned, "model", None), "diffusion_model", None)
        if diff_model is not None:
            count = _patch_fp8_linears_and_norms(diff_model, fp8_tensor_cores, fused_rmsnorm)
            logger.info(
                "[ComfyUI-runbare] Accelerated %d modules (native=%s, lib=%s)",
                count, BACKEND.available, BACKEND.lib_path or "pytorch-fallback",
            )
            if torch_compile != "none":
                cloned.model.diffusion_model = torch.compile(diff_model, mode=torch_compile)
        return (cloned,)


class RunbareLLMChat:
    """Call a local or Tailscale runbare (`bared`) OpenAI endpoint from inside a ComfyUI workflow."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "system_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Rewrite the user's image prompt to be vivid, concise, and clear.",
                    },
                ),
                "base_url": ("STRING", {"default": "http://127.0.0.1:8080/v1"}),
                "model": ("STRING", {"default": "qwen4-35b-a3b:latest"}),
                "api_key": ("STRING", {"default": "runbare"}),
                "max_tokens": ("INT", {"default": 256, "min": 16, "max": 8192}),
                "temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "generate"
    CATEGORY = "runbare/llm"

    def generate(
        self,
        prompt: str,
        system_prompt: str,
        base_url: str,
        model: str,
        api_key: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str]:
        url = base_url.rstrip("/") + "/chat/completions"
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt})
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"].get("content") or ""
        return (content.strip(),)


class RunbareStats:
    """Query live tok/s, TTFT, and host RAM telemetry from a runbare `bared` instance."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "base_url": ("STRING", {"default": "http://127.0.0.1:8080"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("metrics_text",)
    FUNCTION = "fetch"
    CATEGORY = "runbare/telemetry"

    def fetch(self, base_url: str) -> tuple[str]:
        url = base_url.rstrip("/").removesuffix("/v1") + "/metrics"
        with urllib.request.urlopen(url, timeout=5) as resp:
            lines = [l for l in resp.read().decode("utf-8").splitlines() if l and not l.startswith("#")]
        return ("\n".join(lines),)


NODE_CLASS_MAPPINGS = {
    "RunbareAccelerateModel": RunbareAccelerateModel,
    "RunbareLLMChat": RunbareLLMChat,
    "RunbareStats": RunbareStats,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RunbareAccelerateModel": "runbare: Accelerate Model (FP8 + RMSNorm)",
    "RunbareLLMChat": "runbare: Local/Remote LLM Chat",
    "RunbareStats": "runbare: Live Telemetry",
}
