# ComfyUI-Krea2-SM75

**English** · [Русский](README.ru.md)

Automatic, pixel-exact FP16 attention specialization for Krea 2 on NVIDIA Turing (SM75). It reduces redundant K/V storage with grouped attention and fuses Q/K RMSNorm, RoPE and attention gating while preserving the original rounding order.

On an RTX 2070 Super Mobile with 8 GiB VRAM, our Krea 2 Turbo v4 research reached **13.975 s** at 896 × 1152, eight steps. The Turbo experiments had our earlier normalization and residual kernels enabled on both sides. The production plugin was subsequently tested by itself on Moody v4 and BackTo2K.

| Workflow | Reference (s) | SM75 (s) | Time saved |
|---|---:|---:|---:|
| Turbo 896 × 1152 | 15.249 | 13.975 | 8.4% |
| Turbo 1248 × 1600 | 39.107 | 35.100 | 10.2% |
| Turbo 1536 × 1952 | 72.840 | 64.165 | 11.9% |
| Moody v4 W4A4, 896 × 1152 | 16.447 | 15.701 | 4.5% |
| Moody v4 W4A4 Edit | 70.512 | 60.652 | 14.0% |

These are separate matched experiments. The 1 MP Turbo row uses medians of three warm pairs. The other rows use one matched pair each. All images and compared intermediate DiT tensors matched in these studies. [Turbo report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-exact-attention-sm75-20261221.md) · [Moody and Edit report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-moody-sm75-20261221.md)

## Compatibility

- NVIDIA Turing with compute capability 7.5 and FP16 attention.
- Windows x64, PyTorch 2.13.0+cu130, comfy-kitchen 0.2.42 and the verified ComfyUI 0.47.3 source revision.
- Krea 2 with 48 query heads, 12 K/V heads, head dimension 128, batch 1, eligible sequence sizes 2048–12288 and the supported reference mask.

The extension checks library versions, ComfyUI source hashes and input properties. On the first eligible tensor shape, device and mask kind, it compares results exactly against PyTorch. Unsupported calls and failed equality checks retain the native path. The first generation can take longer due to that check.

## Install from source

Use the Python environment that starts ComfyUI. Install CUDA Toolkit 13.0 and Visual Studio 2022 MSVC 14.43, then open an x64 Developer PowerShell for that toolset. From the directory containing your ComfyUI installation, with the appropriate Python selected, run:

```powershell
cd custom_nodes
git clone https://github.com/Lotargo/ComfyUI-Krea2-SM75.git
cd ComfyUI-Krea2-SM75
git clone https://github.com/NVIDIA/cutlass.git cutlass
git -C cutlass checkout da5e086dab31d63815acafdac9a9c5893b1c69e2
python build.py --cutlass cutlass
```

The build produces `grouped.dll` and `edge.dll` in the node's directory. Restart ComfyUI and look for `[Krea2-SM75] ready, guarded FP16 attention` in the server log. You can move the finished five runtime files (`__init__.py`, `grouped.py`, `edge_ops.py` and the two DLLs) together into another matching ComfyUI installation.

Use your regular Krea 2 workflow and standard Load Diffusion Model node. The extension activates automatically. It uses the weights and LoRAs you load. For native W4A4 and INT8 ConvRot weights, see the [quantization lab](https://github.com/Lotargo/sm75-quant-lab).

The first successful acceleration of a shape logs `verified L=...`. Every 224 accelerated attention calls it logs `accelerated=...`. Create a file named `DISABLED` inside this extension directory, or set `KREA2_SM75_DISABLE=1` before starting ComfyUI, to switch back to native attention. Restart after either change.

No model weights are distributed.

[Apache-2.0](LICENSE) · [Attribution](NOTICE.md)
