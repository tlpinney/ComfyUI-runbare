# ComfyUI-runbare

Open-source (MIT / Apache-2.0) ComfyUI custom nodes for [**runbare**](https://runbare.dev):

1. **`runbare: Accelerate Model (FP8 + RMSNorm)`** — Drop between `UNETLoader` and `KSampler` to accelerate FP8 DiT models (`Qwen-Image-Edit-2511`, Flux, Wan, LTX) via the optional native `runbare` CUDA backend (`libcomfy_runbare.so`) or PyTorch fallbacks, plus optional `torch.compile`.
2. **`runbare: Local/Remote LLM Chat`** — Call any local or Tailscale `bared` OpenAI endpoint (`http://127.0.0.1:8080/v1`) right inside a ComfyUI workflow for prompt rewriting, vision/edit instructions, or structured captions.
3. **`runbare: Live Telemetry`** — Pull live `tok/s`, TTFT, and host RAM metrics from `bared`'s `/metrics` endpoint.

## Install

Clone into your ComfyUI `custom_nodes` directory:

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/tlpinney/ComfyUI-runbare.git
```

Restart ComfyUI — the nodes appear under **`runbare/`**.

## Build the Native CUDA Backend (Optional, Recommended on Ada/Hopper/Blackwell)

`ComfyUI-runbare` works out of the box with pure PyTorch. To enable the native CUDA C++ FP8 Tensor Core + fused RMSNorm/AdaLN backend (`csrc/comfy_runbare.cu`, standard CUDA C++ with `cublasLt`), run:

```bash
cd /path/to/ComfyUI/custom_nodes/ComfyUI-runbare
chmod +x build.sh && ./build.sh
```

`build.sh` auto-detects your GPU compute capability (`sm_89`, `sm_90`, `sm_120`, `sm_121`, etc.) and writes `libcomfy_runbare.so` in place, which `RunbareAccelerateModel` loads automatically.

### Measured Op Speedups (NVIDIA DGX Spark · GB10 `sm_121` · `Qwen-Image-Edit-2511` `1664×928`)

| Op (`M=6032, D=3072`) | ComfyUI Default (BF16 dequant) | `runbare` Native FP8 | Speedup |
| :--- | ---: | ---: | ---: |
| Fused AdaLN-Zero Mod | 1.036 ms | **0.322 ms** | **3.22×** |
| FP8 Linear (FFN Up, `→12288`) | 6.884 ms | **2.829 ms** (161.0 TFLOPS) | **2.43×** |
| FP8 Linear (AdaLN 6×, `→18432`) | 8.909 ms | **4.119 ms** (165.8 TFLOPS) | **2.16×** |
| FP8 Linear (QKV/Out, `→3072`) | 2.139 ms | **1.034 ms** (110.1 TFLOPS) | **2.07×** |

## License

Dual-licensed under **MIT** or **Apache-2.0** (`LICENSE-MIT` / `LICENSE-APACHE`).
