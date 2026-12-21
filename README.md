# ComfyUI-Krea2-SM75

**English** · [Русский](README.ru.md)

Automatic FP16 attention and transformer block specialization for Krea 2 on NVIDIA Turing (SM75), with bitwise verification against PyTorch. It reduces redundant K/V storage with grouped attention, fuses Q/K RMSNorm, RoPE and attention gating, and combines block RMSNorm with modulation and gated residual operations while preserving intermediate FP16 rounding.

On an RTX 2070 Super Mobile with 8 GiB VRAM, our Krea 2 Turbo v4 research reached **13.975 s** at 896 × 1152, eight steps (median of three warm runs). The Turbo experiments had our earlier normalization and residual kernels enabled on both sides. The production plugin was subsequently tested by itself on Moody v4 and BackTo2K.

| Workflow | Reference (s) | SM75 (s) | Time saved |
|---|---:|---:|---:|
| Turbo 896 × 1152 | 15.249 | 13.975 | 8.4% |
| Turbo 1248 × 1600 | 39.107 | 35.100 | 10.2% |
| Turbo 1536 × 1952 | 72.840 | 64.165 | 11.9% |
| Moody v4 W4A4, 896 × 1152 | 16.447 | 15.701 | 4.5% |
| Moody v4 W4A4 Edit | 70.512 | 60.652 | 14.0% |

These are separate matched experiments. The 1 MP Turbo row uses medians of three warm pairs. The other rows use one matched pair each. All images and compared intermediate DiT tensors matched in these studies. [Turbo report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-exact-attention-sm75-20261221.md) · [Moody and Edit report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-moody-sm75-20261221.md)

The block kernels were subsequently tested in VEIL's actual Create workflows, using its SDA LoRA and two sampling stages. Attention specialization was enabled throughout. Both conditions ran in the same process with paired seeds and identical graphs.

| Moody v4 W4A4 Create | Attention only (s) | With block operations (s) | Time saved |
|---|---:|---:|---:|
| 896 × 1152 | 18.689 | 17.552 | 6.1% |
| 1232 × 1632 | 47.415 | 41.280 | 12.9% |
| 1504 × 2000 | 77.512 | 74.359 | 4.1% |

The first row is the median of three warm pairs, including one slower run with the new kernels. The larger sizes use one pair each. Additional matched Moody INT8 and BackTo2K W4A4 Edit jobs completed after switching models. All seven RGB pairs matched exactly, and all 24 runtime shape checks succeeded. Stable speed-up for INT8 and Edit remains to be established with warm repeated measurements.

A separate check of the installed extension completed a warm VEIL Create render in **15.595 s** and a warm single-sampler Moody graph in **13.775 s**. The four control renders from that check matched the previous RGB hashes for their respective graphs and seeds exactly. [Full block-kernel and installation report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/veil-krea2-block-kernels-20261221.md) · [Native INT8 and W4A4 weight-mode report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/veil-krea2-weight-modes-20261221.md)

## Compatibility

- NVIDIA Turing with compute capability 7.5 and FP16 attention.
- Windows x64, PyTorch 2.13.0+cu130, comfy-kitchen 0.2.42 and the verified ComfyUI 0.47.3 source revision.
- Krea 2 with 48 query heads, 12 K/V heads, head dimension 128, batch 1, eligible sequence sizes 2048–12288 and the supported reference mask.

The extension checks library versions, ComfyUI source hashes and input properties. On the first eligible tensor shape, device and mask kind, it compares attention against PyTorch. Normalization, modulation and residual operations are verified independently for new eligible shapes. The fused block path supports the checked single-stream graph with batch one. The native reference-specific modulation path remains available, including the guarded RMSNorm operation. Unsupported calls and failed equality checks retain the native path. The first generation can take longer due to those checks.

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

The build produces `grouped.dll`, `edge.dll` and `blocks.dll` in the node's directory. Restart ComfyUI and look for `[Krea2-SM75] ready, guarded FP16 attention` and `[Krea2-SM75] ready, guarded FP16 block operations` in the server log. The runtime files are `__init__.py`, `grouped.py`, `edge_ops.py`, `block_ops.py`, `block_patch.py` and the three DLLs. Move them together into a matching ComfyUI installation.

Use your regular Krea 2 workflow and standard Load Diffusion Model node. The extension activates automatically. It uses the weights and LoRAs you load. For native W4A4 and INT8 ConvRot weights, see the [quantization lab](https://github.com/Lotargo/sm75-quant-lab).

The first successful acceleration of a shape logs `verified L=...` for attention or an operation-specific `verified` entry for block operations. Every 224 accelerated calls or blocks, the log reports the respective counts. Set `KREA2_SM75_BLOCKS_DISABLE=1` before starting ComfyUI to use the attention specialization with stock block operations. Create a file named `DISABLED` inside this extension directory or set `KREA2_SM75_DISABLE=1` to select stock ComfyUI for both. Restart after changing either setting.

No model weights are distributed.

[Apache-2.0](LICENSE) · [Attribution](NOTICE.md)
