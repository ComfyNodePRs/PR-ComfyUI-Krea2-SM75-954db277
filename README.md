# ComfyUI-Krea2-SM75

**English** · [Русский](README.ru.md)

**Verified RGB-identical acceleration for supported Krea 2 workflows on NVIDIA Turing with fixed weights.**

An original Moody v4 checkpoint took about **49.43 s per image** in our early recorded sessions. Our direct W4A4 conversion and exact CUDA specialization subsequently achieved **13.889 s** for a warm 896 × 1152 image on an RTX 2070 Super with 8 GiB VRAM, using eight sampling steps. In the fixed-W4A4 comparison, our CUDA kernels cut time by a further **15.55%**. All **15 out of 15** matched renders with Krea2-SM75 have identical native RGB, including the warm-ups.

[Get the example workflow](workflows/krea2-w4a4.json) · [Install from source](#install-from-source) · [Compare with Turing Utils](#comparison-with-turing-utils) · [Cloud validation](#cloud-validation) · [Measurements and reproduction](benchmarks/comparison.md)

## From original checkpoints to optimized inference

This extension is the runtime component of our [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab). We started with Krea 2 checkpoints released by their respective model authors, then developed two complementary optimizations.

- **Weight conversion.** Our tools convert original BF16 or F32 tensors directly into native INT8 and W4A4 ConvRot checkpoints, with reconstruction-error and payload checks. For Moody v4, direct BF16 → INT8 reduced sampled relative weight reconstruction error from 3.7475% in our earlier FP8-derived conversion to 0.8998%. Direct BF16 → W4A4 improved relative L2 reconstruction error from 17.088% to 16.541% compared with the intermediate INT8 route. The converter uses ConvRot primitives from comfy-kitchen, and ComfyUI provides standard model loading and execution. [Conversion tools and results](https://github.com/Lotargo/sm75-quant-lab).
- **CUDA specialization.** We implemented grouped FP16 attention, fused Q/K RMSNorm, RoPE and attention gating, plus fused block normalization, modulation and gated residual operations. The extension preserves intermediate FP16 rounding and verifies new supported shapes against PyTorch.

The 49.425 s historical median comes from 12 real jobs in two archived sessions using the original released Moody v4 file. The per-job graph settings are unavailable. The later 13.889 s measurement is the median of three warm images in a controlled W4A4 graph. [Historical timings and current data](benchmarks/turing-utils-comparison.json).

The controlled pre-unlock Turbo v4 experiment isolated weight conversion and native execution at 896 × 1152, eight steps, CFG 1, with the same seeds and graph.

| Weight representation | File size (GB) | Warm full-job median |
|---|---:|---:|
| FP16-labelled source* | 24.98 | 43.67 s |
| Our INT8 ConvRot | 13.79 | 24.00 s |
| Our W4A4 ConvRot | 7.54 | **16.66 s** |

*The FP16-labelled source file contains 0.665 GB of FP8 tensors.* The INT8 file in this early series was converted to Q8_CR and losslessly repacked into native safetensors. W4A4 was converted directly from F32. Conversion and native execution reduced warm time by 45.0% for INT8 and 61.9% for W4A4 in that matched series. The following comparisons isolate the additional runtime contribution of our CUDA kernels using fixed converted W4A4 weights. [Original matched quantization report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-pre-unlock-20261220-report.md) · [Conversion and repacking history](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/history.md#keeping-the-same-int8-weights-in-safetensors).

## Comparison with Turing Utils

We compared our extension with [ComfyUI Turing Utils](https://github.com/wjie98/comfyui-turing-utils/blob/0b5218fb38ea533bff02658c267ca69273e0cec2/README.md) using the same RTX 2070 Super, our converted weights, text encoder, prompts, seeds and sampling settings. Native execution and Krea2-SM75 use the standard loader. Turing Utils uses its own ConvRot loader with `force_int8_gemm=false`. Turing Utils was built from commit `0b5218f` with kernel package 0.48.0 for SM75. W8A8 and Sage refer to its attention backends. Every DiT in these tests uses our W4A4 ConvRot checkpoint.

### Moody v4 | 896 × 1152

| Runtime | Warm full-job median | Identical RGB pairs |
|---|---:|---:|
| Native ComfyUI, our W4A4 | 16.447 s | Reference |
| **Krea2-SM75** | **13.889 s** | **3/3** |
| Turing Utils W8A8 | 13.427 s | 0/3 |
| Turing Utils Sage | 13.775 s | 0/3 |
| Turing Utils SDPA | 16.477 s | 3/3 |

![Five matched 1 MP renders from seed 27001, showing identical output for native ComfyUI, Krea2-SM75 and Turing SDPA](benchmarks/images/moody-1mp-seed27001.png)

All five configurations ran three warm seeds. Krea2-SM75 reduced time by 15.55% against native execution. Here W8A8 had the shortest time, 0.462 s ahead of Krea2-SM75, with changes in composition and details in each matched image.

### Resolution scaling

| Resolution | Native ComfyUI | Krea2-SM75 | Turing W8A8 |
|---|---:|---:|---:|
| 896 × 1152 | 16.447 s | 13.889 s | 13.427 s |
| 1232 × 1632 | 41.544 s | 35.270 s | 29.198 s |
| 1504 × 2000 | 77.900 s | 65.324 s | 49.662 s |

![End-to-end timing comparison and scaling by resolution](benchmarks/images/moody-timing.png)

The 1 MP row and the first scaling point in the chart use the three-run median, and each higher resolution has one matched warm measurement. Krea2-SM75 preserved every corresponding native RGB image at all three resolutions. The W8A8 advantage in elapsed time was larger at the measured higher resolutions. [3 MP image comparison](benchmarks/images/moody-3mp-seed27001.png).

### Long prompts | Turbo v4, 638 text tokens

| Runtime | Warm full-job median | Identical RGB pairs | Median RGB SSIM |
|---|---:|---:|---:|
| Native ComfyUI, our W4A4 | 19.841 s | Reference | 1.000 |
| **Krea2-SM75** | **16.963 s** | **3/3** | **1.000** |
| Turing Utils W8A8 | 15.825 s | 0/3 | 0.553 |
| Turing Utils Sage | 16.323 s | 0/3 | 0.476 |
| Turing Utils SDPA | 20.147 s | 3/3 | 1.000 |

![Long-prompt outputs from all five configurations with the same seed 27003](benchmarks/images/turbo-long-seed27003.png)

During the long-prompt experiment, both W8A8 and Sage executed their kernels for the 638-token text sequence and the 4670-token joint sequence. In the short Turbo series, the traced W8A8 text-attention call used the standard fallback because 42 tokens fall below the split-attention kernel's 64-token minimum.

![Time and native-image fidelity with 42 and 638 text tokens](benchmarks/images/turbo-prompt-length.png)

On the two shared seeds between the short and long Turbo series, the W8A8 time advantage over Krea2-SM75 grew from **0.453 s to 1.111 s**. Its median SSIM against the corresponding native image changed from 0.688 to 0.574. Our RGB remained identical. These are measurements of two different prompts (the negative prompt also changed, with CFG 1 and cached conditioning). Each prompt uses its own native reference.

[Short-prompt Turbo comparison](benchmarks/images/turbo-short-seed27001.png) · Full-size images for long-prompt seed 27003 ([native](examples/long-638/stock.png), [Krea2-SM75](examples/long-638/krea2-sm75.png), [W8A8](examples/long-638/turing-w8a8.png), [Sage](examples/long-638/turing-sage.png), [SDPA](examples/long-638/turing-sdpa.png)).

The current head-to-head series contains 61 completed jobs, including 42 warm measurements. [Full per-seed timings, graph and RGB checks, VRAM and fidelity metrics](benchmarks/comparison.md) · [Machine-readable evidence](benchmarks/turing-utils-comparison.json).

## Cloud validation

We reproduced the additional CUDA kernel improvements on two independent Tesla T4 workers in Colab and Kaggle. Each paired comparison uses the same converted checkpoint, graph, prompt and seed. All **44/44 paired T4 images matched stock RGB**, including the initial jobs and the exact laptop-encoder trial.

### From published weights to our converted weights and CUDA kernels

Official Turbo warm full-job medians at 896 × 1152, eight steps.

| GPU and series | Published FP8 scaled (s) | Our INT8, native → SM75 (s) | Our W4A4, native → SM75 (s) |
|---|---:|---:|---:|
| Colab T4 | 56.042 | 41.908 → 37.142 | 27.883 → **21.702** |
| Kaggle T4, initial format series | 54.994 | 41.007 | 27.081 |
| Kaggle T4, corrected loader rerun | n/a | 42.078 → 37.447 | 25.955 → **22.683** |
| Colab L4, native Ada | 16.804 | 13.431 | **9.805** |

Single converted-weight values are native execution, and arrows compare the same weights with and without our additional kernels. The original FP8 on Kaggle was measured in the initial series. The independently converted official W4A4 payload on L4 differs from the T4 payload. On L4 the separate native BF16 check gave 20.374 s. On Colab T4, conversion with native execution saved 28.1584 s and our additional kernels saved 6.1816 s. The combined improvement was 61.28% less time, with 82% of that measured time saving coming from conversion and native execution.

| Our W4A4 conversion of official Turbo | Colab native → SM75 | Kaggle corrected native → SM75 |
|---|---:|---:|
| 896 × 1152 | 27.883 → **21.702 s** | 25.955 → **22.683 s** |
| 1232 × 1632 | 68.323 → **55.951 s** | 69.101 → **55.492 s** |
| 1504 × 2000 | 124.809 → **99.041 s** | 124.853 → **98.551 s** |

These scaling measurements use the converted W4A4 file throughout each paired comparison. The Colab pair at 1 MP isolates the 22.17% additional time reduction from our CUDA kernels.

![Official Krea 2 Turbo on Colab T4, same seed and different weight representations](benchmarks/images/cloud-krea2-quality-seed27001.png)

The images above illustrate the weight conversion comparison. For the kernel-only experiments, each accelerated image matches the corresponding native image with the same weights.

| Our exact Turbo18plus v4 W4A4 | Colab T4 native → SM75 | Kaggle T4 native → SM75 | Colab L4, native Ada |
|---|---:|---:|---:|
| 896 × 1152 | 25.806 → **21.697 s** | 25.890 → **21.736 s** | 9.879 s |
| 1248 × 1600 | 67.102 → **55.316 s** | 66.698 → **54.296 s** | 23.493 s |
| 1536 × 1952 | 123.787 → **97.101 s** | 121.816 → **95.267 s** | 39.326 s |

The 1 MP rows use the median of three warm jobs, and the larger sizes use one matched warm job each. The two exact v4 checkpoint files were verified by their original SHA-256 on all three workers. At 1 MP, our exact v4 INT8 also gave 41.975 → 37.218 s in Colab T4, 41.236 → 36.926 s in Kaggle T4 and 13.441 s in native execution on L4. The L4 series evaluates our converted weights through the native Ada backend. Our SM75 CUDA kernels target Turing. Cross-device RGB hashes differed even with identical weight files. The within-device T4 results retained the same RGB when the kernel extension was enabled.

[Exact v4 images on T4](benchmarks/images/cloud-turbo-v4-quality-seed26011.png) · [Exact local pipeline on laptop and T4](benchmarks/images/local-kaggle-exact-pipeline.png) · [Official Turbo on L4](benchmarks/images/cloud-l4-krea2-quality-seed27001.png) · [Exact v4 on L4](benchmarks/images/cloud-l4-turbo-v4-quality-seed26011.png).

The original 896 × 1152 W4A4 Colab T4 PNGs for seed 26011 are available separately ([stock](examples/cloud-t4-26011/stock.png), [Krea2-SM75](examples/cloud-t4-26011/krea2-sm75.png)). Both decode to the RGB SHA-256 `8bc64c933f10959961c8f2639caca863a61d98d50a104ea8962b276f10d7d2ae`.

[Full cloud report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud-validation-20261221.md) · [Timing and RGB hash data](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud-validation.json) · [Cloud charts](https://github.com/Lotargo/sm75-quant-lab/blob/main/charts/README.md) · [Cloud reproduction](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/reproduce.md#reproduce-the-cloud-series).

## Example workflows

The extension activates automatically at ComfyUI startup. Both examples contain nine standard ComfyUI nodes, with a fixed seed, eight Euler/simple steps, CFG 1 and a 896 × 1152 latent.

| Importable workflow | Positive text tokens | Seed |
|---|---:|---:|
| [Krea 2 W4A4](workflows/krea2-w4a4.json) | 42 | 27001 |
| [Krea 2 W4A4, long prompt](workflows/krea2-w4a4-long.json) | 638 | 27003 |

The provided workflows select the following files.

| ComfyUI model directory | Expected file |
|---|---|
| `models/diffusion_models/` | `Krea2Turbo18plusv4-W4A4-ConvRot-from-F32.safetensors` |
| `models/text_encoders/` | `qwen3vl_4b-INT8-ConvRot.safetensors` |
| `models/vae/` | `qwen_image_vae.safetensors` |

Create the converted weights with our [SM75 Quant Lab converter](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/reproduce.md). Obtain the original diffusion checkpoint from its author. The scaled FP8 [source text encoder](https://huggingface.co/Comfy-Org/Krea-2/blob/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors) and [Qwen Image VAE](https://huggingface.co/Comfy-Org/Krea-2/tree/main/vae) are available in the Krea 2 model distribution.

From a checkout of SM75 Quant Lab, using your ComfyUI Python environment, substitute the path to your original source checkpoint in the following commands.

```powershell
python tools/quantize.py original-turbo-v4-f32.safetensors Krea2Turbo18plusv4-W4A4-ConvRot-from-F32.safetensors --architecture krea2 --format w4a4
python tools/convert_encoder.py qwen3vl_4b_fp8_scaled.safetensors qwen3vl_4b-INT8-ConvRot.safetensors
```

Put the resulting files in their model directories, or select your compatible Krea 2 checkpoint and encoder in their respective loaders. Use the default weight dtype. Model weights are obtained or converted separately.

Import either JSON into ComfyUI, select your installed files if their names differ, and queue the graph. Both workflows were exported, re-imported and rendered through ComfyUI 0.47.3. The resulting RGB hashes exactly match the recorded native references. [Workflow verification](workflows/verification.json)

## Compatibility

- NVIDIA Turing with compute capability 7.5 and FP16 attention.
- Windows x64 and Linux x86_64, PyTorch 2.13.0+cu130, comfy-kitchen 0.2.42 and the verified ComfyUI 0.47.3 revision `e99239b`.
- Krea 2 with 48 query heads, 12 K/V heads, head dimension 128, batch 1, eligible sequence sizes 2048–12288 and the supported reference mask.

The extension checks library versions, ComfyUI source hashes and input properties. On the first eligible tensor shape, device and mask kind, it compares attention against PyTorch. Normalization, modulation and residual operations are verified independently for new eligible shapes. The fused block path supports the checked single-stream graph with batch one. The native reference-specific modulation path remains available, including the guarded RMSNorm operation. Unsupported calls and failed equality checks retain the native path. The first generation can take longer due to those checks.

Pixel equality is defined as decoded RGB equality to stock ComfyUI with the same checkpoint, workflow and seed. Quantization quality is covered by the separate [weight-conversion research](https://github.com/Lotargo/sm75-quant-lab#which-source-should-you-quantize).

## Install from source

Use the Python environment that starts ComfyUI. Install CUDA Toolkit 13.0. On Windows, install Visual Studio 2022 MSVC 14.43 and open an x64 Developer PowerShell for that toolset. On Linux, use a CUDA-compatible C++ compiler and make `nvcc` available on PATH. From the ComfyUI installation directory run the following in the selected Python environment.

```powershell
cd custom_nodes
git clone https://github.com/Lotargo/ComfyUI-Krea2-SM75.git
cd ComfyUI-Krea2-SM75
git clone https://github.com/NVIDIA/cutlass.git cutlass
git -C cutlass checkout da5e086dab31d63815acafdac9a9c5893b1c69e2
python build.py --cutlass cutlass
```

The build produces `grouped.dll`, `edge.dll` and `blocks.dll` on Windows or `libgrouped_sm75.so`, `libedge_sm75.so` and `libblocks_sm75.so` on Linux in the extension folder. Restart ComfyUI and look for the following in the server log.

```text
[Krea2-SM75] ready, guarded FP16 attention
[Krea2-SM75] ready, guarded FP16 block operations
```

The runtime consists of `__init__.py`, `grouped.py`, `edge_ops.py`, `block_ops.py`, `block_patch.py` and the three platform libraries. Keep these files together in a matching ComfyUI installation. The Linux build and import check passed for all three libraries. The T4 inference series used the equivalent Linux adaptation of the earlier runtime revision. [Build verification and data](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud/linux-portability-verification.json).

Use your regular Krea 2 workflow and standard Load Diffusion Model node. The first successful acceleration of a shape logs `verified L=...` for attention or an operation-specific `verified` entry for block operations. Every 224 accelerated calls or blocks, the log reports the respective counts.

For matched A/B tests, set `KREA2_SM75_BLOCKS_DISABLE=1` before starting ComfyUI to use the attention specialization with stock block operations. Create a file named `DISABLED` inside this extension directory or set `KREA2_SM75_DISABLE=1` to select stock ComfyUI for both. Restart after changing either setting. [Reproducing the Turing Utils comparison](benchmarks/comparison.md#reproduction).

## Earlier kernel measurements

<details>
<summary>Verified attention, block kernels and installed VEIL workflows</summary>

The earlier Turbo v4 series used our W4A4 checkpoint and included our prior normalization and residual kernels in both conditions. The Moody v4 attention-only experiments used converted weights and disabled those earlier kernels in both conditions.

| Workflow | Reference (s) | SM75 (s) | Time saved |
|---|---:|---:|---:|
| Turbo 896 × 1152 | 15.249 | 13.975 | 8.4% |
| Turbo 1248 × 1600 | 39.107 | 35.100 | 10.2% |
| Turbo 1536 × 1952 | 72.840 | 64.165 | 11.9% |
| Moody v4 W4A4, 896 × 1152 | 16.447 | 15.701 | 4.5% |
| Moody v4 W4A4 Edit | 70.512 | 60.652 | 14.0% |

The first Turbo row uses medians of three warm pairs. The other rows use one matched pair each. All images and compared intermediate DiT tensors matched in these studies. [Turbo report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-exact-attention-sm75-20261221.md) · [Moody and Edit report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-moody-sm75-20261221.md)

The subsequent block-operation experiment used VEIL's actual Create workflows, SDA LoRA and two sampling stages, with attention specialization enabled throughout.

| Moody v4 W4A4 Create | Attention only (s) | With block operations (s) | Time saved |
|---|---:|---:|---:|
| 896 × 1152 | 18.689 | 17.552 | 6.1% |
| 1232 × 1632 | 47.415 | 41.280 | 12.9% |
| 1504 × 2000 | 77.512 | 74.359 | 4.1% |

The first row is the median of three warm pairs, including one slower run with the new kernels. The larger sizes use one pair each. Additional matched Moody INT8 and BackTo2K W4A4 Edit jobs completed after switching models. All seven RGB pairs matched exactly, and all 24 runtime shape checks succeeded. Stable speed-up for INT8 and Edit remains to be established with warm repeated measurements.

A separate check of the installed extension completed a warm VEIL Create render in 15.595 s and a warm single-sampler Moody graph in 13.775 s. The four control renders from that check matched the previous RGB hashes for their respective graphs and seeds exactly. [Full block-kernel and installation report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/veil-krea2-block-kernels-20261221.md) · [Native INT8 and W4A4 weight-mode report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/veil-krea2-weight-modes-20261221.md)

</details>

[Apache-2.0](LICENSE) · [Attribution](NOTICE.md)
