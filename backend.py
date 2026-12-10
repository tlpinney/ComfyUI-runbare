"""Dynamic loader for the optional CUDA acceleration library (`libcomfy_runbare.so`).

When built locally with `./build.sh` (or located via `RUNBARE_COMFY_LIB`),
`ComfyUI-runbare` dispatches FP8 linear, RMSNorm, and AdaLN ops via ctypes.
Otherwise it falls back transparently to standard PyTorch ops.
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger("ComfyUI-runbare")

_DEFAULT_SEARCH_PATHS = [
    os.environ.get("RUNBARE_COMFY_LIB", ""),
    str(Path(__file__).resolve().parent / "libcomfy_runbare.so"),
    str(Path.home() / ".local" / "libexec" / "runbare" / "libcomfy_runbare.so"),
    str(Path.home() / ".local" / "libexec" / "runbare" / "libcomfy_runbare_sm121.so"),
]


class RunbareNativeBackend:
    """Thin ctypes wrapper around the optional `libcomfy_runbare` C ABI."""

    def __init__(self) -> None:
        self.lib: Optional[ctypes.CDLL] = None
        self.lib_path: Optional[str] = None
        self._load()

    def _load(self) -> None:
        for candidate in _DEFAULT_SEARCH_PATHS:
            if not candidate or not os.path.isfile(candidate):
                continue
            try:
                lib = ctypes.CDLL(candidate)
                lib.runbare_rmsnorm_bf16.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
                ]
                lib.runbare_adaln_bf16.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
                ]
                lib.runbare_fp8_linear_bf16.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_float, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ]
                lib.runbare_fp8_linear_bf16.restype = ctypes.c_int
                self.lib = lib
                self.lib_path = candidate
                logger.info("[ComfyUI-runbare] Loaded native backend: %s", candidate)
                return
            except OSError as exc:
                logger.warning("[ComfyUI-runbare] Failed to load %s: %s", candidate, exc)

    @property
    def available(self) -> bool:
        return self.lib is not None

    def rmsnorm(self, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        w = weight.to(device=x.device, dtype=x.dtype) if (weight.dtype != x.dtype or weight.device != x.device) else weight
        if (
            self.lib is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and x.shape[-1] >= 512
            and x.shape[-1] % 8 == 0
        ):
            orig_shape = x.shape
            x2d = x.contiguous().view(-1, orig_shape[-1])
            w1d = w.contiguous()
            out = torch.empty_like(x2d)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            self.lib.runbare_rmsnorm_bf16(
                x2d.data_ptr(), w1d.data_ptr(), out.data_ptr(),
                x2d.shape[0], x2d.shape[1], float(eps), stream,
            )
            return out.view(orig_shape)
        return F.rms_norm(x, (x.shape[-1],), w, eps)

    def adaln_mod(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        if (
            self.lib is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and scale.dtype == torch.bfloat16
            and shift.dtype == torch.bfloat16
            and x.shape[-1] % 8 == 0
            and scale.numel() == x.shape[-1]
            and shift.numel() == x.shape[-1]
        ):
            orig_shape = x.shape
            x2d = x.contiguous().view(-1, orig_shape[-1])
            s1d = scale.contiguous().view(-1)
            h1d = shift.contiguous().view(-1)
            out = torch.empty_like(x2d)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            self.lib.runbare_adaln_bf16(
                x2d.data_ptr(), s1d.data_ptr(), h1d.data_ptr(), out.data_ptr(),
                x2d.shape[0], x2d.shape[1], float(eps), stream,
            )
            return out.view(orig_shape)
        return F.layer_norm(x, (x.shape[-1],), eps=eps) * (1.0 + scale) + shift

    def fp8_linear(
        self,
        x: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        N = w_fp8.shape[0]
        x2d = x.contiguous().view(-1, K)
        M = x2d.shape[0]

        if (
            self.lib is not None
            and x.is_cuda
            and w_fp8.is_cuda
            and x.dtype == torch.bfloat16
            and w_fp8.dtype == torch.float8_e4m3fn
            and w_scale.numel() == 1
            and K % 16 == 0
            and N % 16 == 0
            and M >= 16
        ):
            amax = x2d.abs().amax().float().clamp(min=1e-6)
            x_scale_val = (amax / 448.0).item()
            d_sx = torch.tensor([x_scale_val], device=x.device, dtype=torch.float32)
            d_sw = w_scale.to(device=x.device, dtype=torch.float32).reshape(1).contiguous()
            out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            rc = self.lib.runbare_fp8_linear_bf16(
                x2d.data_ptr(), w_fp8.contiguous().data_ptr(),
                d_sx.data_ptr(), d_sw.data_ptr(), 1.0 / x_scale_val,
                out.data_ptr(), M, N, K, stream,
            )
            if rc == 0:
                if bias is not None:
                    out = out + bias.to(dtype=out.dtype)
                return out.view(*orig_shape[:-1], N)

        # Fallback: standard PyTorch dequant + F.linear
        w_bf16 = w_fp8.to(dtype=x.dtype) * w_scale.to(dtype=x.dtype)
        return F.linear(x, w_bf16, bias.to(dtype=x.dtype) if bias is not None else None)


BACKEND = RunbareNativeBackend()

_ORIG_F_RMS_NORM = None
_AUTO_ACCEL_INSTALLED = False


def install_auto_accelerate_hook() -> bool:
    """Safely auto-patch `torch.nn.functional.rms_norm` globally to use our
    async BF16 CUDA RMSNorm kernel when eligible, with transparent fallback to
    stock PyTorch for all other dtypes, CPU/offloaded tensors, or `weight=None`.

    Because `comfy.ops.RMSNorm` resolves LoRA `weight_function` patches and
    weight casts before invoking `F.rms_norm`, this hook is LoRA-safe and
    offload-safe across Flux, Qwen-Image-Edit, Wan, and SDXL.

    Enabled by default (`RUNBARE_AUTO_ACCEL=1`); set `RUNBARE_AUTO_ACCEL=0` to disable.
    """
    global _ORIG_F_RMS_NORM, _AUTO_ACCEL_INSTALLED
    if _AUTO_ACCEL_INSTALLED:
        return False
    if os.environ.get("RUNBARE_AUTO_ACCEL", "1").strip().lower() in ("0", "false", "no"):
        return False
    if not BACKEND.available or not hasattr(F, "rms_norm"):
        return False

    _ORIG_F_RMS_NORM = F.rms_norm
    orig_rms_norm = _ORIG_F_RMS_NORM

    def _runbare_rms_norm(
        input: torch.Tensor,
        normalized_shape,
        weight: Optional[torch.Tensor] = None,
        eps: Optional[float] = None,
    ) -> torch.Tensor:
        if (
            weight is not None
            and input.is_cuda
            and weight.is_cuda
            and input.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and weight.ndim == 1
            and len(normalized_shape) == 1
            and normalized_shape[0] == input.shape[-1]
            and input.shape[-1] >= 512
            and input.shape[-1] % 8 == 0
        ):
            orig_shape = input.shape
            x2d = input.contiguous().view(-1, orig_shape[-1])
            w1d = weight.contiguous()
            out = torch.empty_like(x2d)
            eff_eps = float(eps) if eps is not None else float(torch.finfo(input.dtype).eps)
            stream = torch.cuda.current_stream(input.device).cuda_stream
            BACKEND.lib.runbare_rmsnorm_bf16(
                x2d.data_ptr(),
                w1d.data_ptr(),
                out.data_ptr(),
                x2d.shape[0],
                x2d.shape[1],
                eff_eps,
                stream,
            )
            return out.view(orig_shape)
        return orig_rms_norm(input, normalized_shape, weight, eps)

    _runbare_rms_norm._runbare_auto_accel = True  # type: ignore[attr-defined]
    F.rms_norm = _runbare_rms_norm  # type: ignore[assignment]

    # Also accelerate unscaled FP8 weights on `comfy.ops.manual_cast.Linear`
    # (e.g. `qwen_image_2512_fp8_e4m3fn`, `wan2.1_i2v_480p_14B_fp8_e4m3fn`),
    # where ComfyUI otherwise dequantizes FP8->BF16 on every forward pass.
    # Strictly leaves `fp8_ops.Linear` (which already uses `torch._scaled_mm`),
    # LoRA-patched layers (`weight_function`/`bias_function`), and offloaded weights untouched.
    fp8_hooked = False
    try:
        import comfy.ops as _comfy_ops  # type: ignore

        mc_linear = getattr(getattr(_comfy_ops, "manual_cast", None), "Linear", None)
        if mc_linear is not None and not getattr(mc_linear.forward_comfy_cast_weights, "_runbare_auto_accel", False):
            orig_mc_fwd = mc_linear.forward_comfy_cast_weights
            one_scales: dict[int, torch.Tensor] = {}

            def _runbare_mc_fp8_forward(self, input: torch.Tensor):
                w = getattr(self, "weight", None)
                if (
                    type(self) is mc_linear
                    and w is not None
                    and w.is_cuda
                    and w.dtype == torch.float8_e4m3fn
                    and input.is_cuda
                    and input.dtype == torch.bfloat16
                    and not getattr(self, "weight_function", None)
                    and not getattr(self, "bias_function", None)
                    and getattr(self, "scale_weight", None) is None
                ):
                    b = getattr(self, "bias", None)
                    if b is None or b.is_cuda:
                        K = input.shape[-1]
                        N = w.shape[0]
                        M = input.numel() // max(1, K)
                        if K % 16 == 0 and N % 16 == 0 and M >= 16:
                            dev_idx = input.device.index or 0
                            sc = one_scales.get(dev_idx)
                            if sc is None:
                                sc = torch.ones((1,), device=input.device, dtype=torch.float32)
                                one_scales[dev_idx] = sc
                            return BACKEND.fp8_linear(input, w, sc, b)
                return orig_mc_fwd(self, input)

            _runbare_mc_fp8_forward._runbare_auto_accel = True  # type: ignore[attr-defined]
            mc_linear.forward_comfy_cast_weights = _runbare_mc_fp8_forward  # type: ignore[method-assign]
            fp8_hooked = True
    except Exception:
        pass

    _AUTO_ACCEL_INSTALLED = True
    logger.info(
        "[ComfyUI-runbare] Installed global auto-accelerate hook (BF16 RMSNorm D>=512, unscaled_fp8=%s)",
        fp8_hooked,
    )
    return True
