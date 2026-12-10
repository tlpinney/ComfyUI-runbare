"""Smoke tests for ComfyUI-runbare node registration and PyTorch fallback path."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))

import torch
import torch.nn as nn

pkg_name = "comfyui_runbare_test"
spec = importlib.util.spec_from_file_location(pkg_name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
mod = importlib.util.module_from_spec(spec)
sys.modules[pkg_name] = mod
spec.loader.exec_module(mod)


class _DummyPatcher:
    def __init__(self, diff_model: nn.Module) -> None:
        self.model = type("M", (), {"diffusion_model": diff_model})()

    def clone(self):
        return self


def test_node_mappings_and_accelerate():
    assert "RunbareAccelerateModel" in mod.NODE_CLASS_MAPPINGS
    assert "RunbareLLMChat" in mod.NODE_CLASS_MAPPINGS
    assert "RunbareStats" in mod.NODE_CLASS_MAPPINGS

    lin = nn.Linear(32, 64, bias=False)
    lin.weight = nn.Parameter(torch.randn(64, 32).to(torch.float8_e4m3fn), requires_grad=False)
    lin.scale_weight = torch.tensor([0.05], dtype=torch.float32)

    patcher = _DummyPatcher(nn.Sequential(lin))
    node = mod.NODE_CLASS_MAPPINGS["RunbareAccelerateModel"]()
    (out_patcher,) = node.accelerate(patcher, fp8_tensor_cores=True, fused_rmsnorm=True, torch_compile="none")
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    y = out_patcher.model.diffusion_model(x)
    assert y.shape == (4, 64) and y.dtype == torch.bfloat16

    # Non-scalar FP8 scale_weight must be skipped cleanly (never crash on reshape(1))
    lin_blk = nn.Linear(32, 64, bias=False)
    lin_blk.weight = nn.Parameter(torch.randn(64, 32).to(torch.float8_e4m3fn), requires_grad=False)
    lin_blk.scale_weight = torch.ones((64, 1), dtype=torch.float32)
    p2 = _DummyPatcher(nn.Sequential(lin_blk))
    node.accelerate(p2, fp8_tensor_cores=True, fused_rmsnorm=True, torch_compile="none")
    assert not getattr(lin_blk, "_runbare_patched", False)

    print("OK: RunbareAccelerateModel smoke test passed!")


if __name__ == "__main__":
    test_node_mappings_and_accelerate()
