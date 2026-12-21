# Matched comparison with Turing Utils

[Repository home](../README.md) · [Short workflow](../workflows/krea2-w4a4.json) · [Long workflow](../workflows/krea2-w4a4-long.json) · [Machine-readable evidence](turing-utils-comparison.json)

21 December 2026

## Context and contributions

The original Moody v4 checkpoint was released by its model author. Our archived pre-conversion sessions using that original file recorded the following full-job times.

| Archived session | Recorded jobs (s) | Median (s) |
|---|---|---:|
| 30 November, first series | 55.94, 46.89, 49.80, 45.97, 49.05, 65.75 | 49.425 |
| 30 November, second series | 59.14, 47.87, 51.89, 36.69, 52.81, 36.30 | 49.880 |

The combined median was 49.425 s across 12 jobs. These are historical operational measurements from the original-model sessions. Per-job graph settings were unavailable in those archived logs. The later controlled W4A4 Moody v4 experiment reached 13.889 s with our extension.

The broader research has two principal contributions. Our [weight-conversion pipeline](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/reproduce.md) creates validated native INT8 and W4A4 ConvRot checkpoints from the original precision tensors, using comfy-kitchen's ConvRot primitives. Our [CUDA specialization](../README.md) accelerates FP16 Krea 2 attention and transformer block operations while preserving intermediate rounding. ComfyUI provides the standard loading and execution environment. The original checkpoint authors, comfy-kitchen, ComfyUI, PyTorch and CUTLASS are acknowledged in [NOTICE](../NOTICE.md).

The paired Turbo v4 experiment before the driver unlock measured 43.67 s with the FP16-labelled source, 24.00 s with our INT8 ConvRot file and 16.66 s with our W4A4 ConvRot file. It used the same graph and seeds, and four warm frames for each format. The FP16-labelled source includes some FP8 tensors. The INT8 file in that series came from the Q8_CR conversion and lossless safetensors repack, and W4A4 was converted directly from F32. That series measures the effect of our conversion and native execution. [Published quantization experiment](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/krea2-pre-unlock-20261220-report.md).

The current head-to-head study fixes our directly converted W4A4 weights while changing the runtime implementation.

## Experimental conditions

| Setting | Recorded value |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 Super, 8 GiB, SM75 |
| Driver | 616.92 |
| Operating system | Windows x64 |
| ComfyUI | 0.47.3, `e99239bf30d448c613b640a05e352dfe41d3834f` |
| PyTorch / comfy-kitchen | 2.13.0+cu130 / 0.2.42 |
| Krea2-SM75 | Runtime from `8c699f6`, verified installed library and source SHA-256 values in the data file |
| Turing Utils | `0b5218fb38ea533bff02658c267ca69273e0cec2`, compiled kernel package 0.48.0 targeting SM75 |
| KSampler | Euler, Simple, 8 steps, CFG 1, denoise 1, batch 1 |
| Text encoder / VAE | Qwen3-VL-4B INT8 ConvRot and Qwen Image VAE FP16 |
| Runtime flags | DynamicVRAM enabled, FP16 VAE |

The compared weight files are our Moody v4 W4A4 conversion from BF16 and Turbo v4 W4A4 conversion from F32. Exact checkpoint filenames, bytes and SHA-256 hashes, encoder and VAE identities, pinned source commits and the native plugin file hashes are recorded in [the evidence JSON](turing-utils-comparison.json). Each task uses one sampler and the same model, conditioning, latent, sampling parameters and seed within its matched experiment.

Each runtime starts in an isolated ComfyUI process. Native and Krea2-SM75 use the standard Load Diffusion Model node. Turing Utils uses its public Load ConvRot DiT loader with `force_int8_gemm=false` and the selected attention backend. Its loader validated 256 W4A4 layers. Timing is full ComfyUI job time from execution_start to execution_success. A warm-up render precedes the measured seeds, and the sampler and VAE execute for every measured frame. Count-only tracing establishes whether the candidate attention kernel actually runs. GPU memory is sampled from total device memory every 500 ms. The tables report the maximum observed device-memory peak across the measured warm jobs for each runtime and resolution.

The evidence covers 61 completed jobs and 42 measured warm jobs. The comparison checks the saved API graphs and decoded RGB SHA-256. An identical RGB hash is the criterion for exact reproduction. SSIM and RGB mean absolute error measure fidelity to the native rendering of the same prompt and seed. The image examples allow visual assessment of composition and details.

## Moody v4, short prompt

Three measured warm seeds (27001, 27002, 27003) at 896 × 1152, following one eight-step warm-up.

| Runtime | Full-job median (s) | Measured range (s) | Sampler median (s) | Exact RGB | Peak device memory (MiB) |
|---|---:|---|---:|---:|---:|
| Native ComfyUI, our W4A4 | 16.447 | 16.367–16.468 | 15.814 | Reference | 7562 |
| Krea2-SM75 | 13.889 | 13.888–13.986 | 13.280 | 3/3 | 7545 |
| Turing W8A8 | 13.427 | 13.362–13.497 | 12.792 | 0/3 | 7137 |
| Turing Sage | 13.775 | 13.772–13.905 | 13.131 | 0/3 | 6963 |
| Turing SDPA | 16.477 | 16.410–16.491 | 15.862 | 3/3 | 7484 |

![Matched Moody v4 examples, seed 27001](images/moody-1mp-seed27001.png)

### Resolution scaling

| Resolution | Native ComfyUI (s) | Krea2-SM75 (s) | Turing W8A8 (s) | Krea2-SM75 time saved |
|---|---:|---:|---:|---:|
| 896 × 1152 | 16.447 | 13.889 | 13.427 | 15.55% |
| 1232 × 1632 | 41.544 | 35.270 | 29.198 | 15.10% |
| 1504 × 2000 | 77.900 | 65.324 | 49.662 | 16.14% |

The first row and the first scaling point in the chart use the three-run median. At 2 MP and 3 MP, each configuration has a four-step warm-up and one measured eight-step job at seed 27001. The four matched Krea2-SM75 renders at these two sizes, including warm-ups, preserve native RGB. W8A8 changes the resulting images and its measured time advantage was larger at the higher resolutions.

![Timing in the five-mode series and resolution scaling using the same measurements as the table](images/moody-timing.png)

![Matched Moody v4 examples at 1504 × 2000](images/moody-3mp-seed27001.png)

## Turbo v4, short and long prompts

The short and long Turbo graphs use the same W4A4 checkpoint converted directly from F32. These 896 × 1152 runs include one four-step warm-up followed by measured eight-step jobs.

| Runtime | Short prompt (42 tokens), 2-run median (s) | Long prompt (638 tokens), 3-run median (s) | Long RGB exact |
|---|---:|---:|---:|
| Native ComfyUI, our W4A4 | 16.257 | 19.841 | Reference |
| Krea2-SM75 | 13.946 | 16.963 | 3/3 |
| Turing W8A8 | 13.493 | 15.825 | 0/3 |
| Turing Sage |  | 16.323 | 0/3 |
| Turing SDPA |  | 20.147 | 3/3 |

![Short Turbo v4 examples](images/turbo-short-seed27001.png)

For the 638-token prompt, the complete positive-text plus image sequence is 4670 tokens. All three measured Krea2-SM75 and SDPA images reproduce stock RGB. Both W8A8 and Sage produce visibly different images at each seed, including changes to the station, clock, locomotive and track layout.

| Runtime at 638 tokens | Warm job range (s) | Sampler median (s) | Median RGB SSIM | Peak device memory (MiB) |
|---|---|---:|---:|---:|
| Native ComfyUI | 19.649–19.877 | 19.164 | 1.0000 | 7188 |
| Krea2-SM75 | 16.907–17.020 | 16.352 | 1.0000 | 7576 |
| Turing W8A8 | 15.816–15.833 | 15.212 | 0.5529 | 7600 |
| Turing Sage | 16.307–16.518 | 15.714 | 0.4762 | 7633 |
| Turing SDPA | 20.058–20.201 | 19.521 | 1.0000 | 7151 |

![Long Turbo v4 examples with seed 27003](images/turbo-long-seed27003.png)

The five full-resolution PNG files from this matched seed are included in [examples/long-638](../examples/long-638). The evidence file includes hashes of both the original PNG files and their decoded RGB bytes.

### Paired prompt-length analysis

For the two seeds shared by both Turbo series, all weight identities, source revisions, runtime library hashes and non-prompt graph inputs were matched. The positive prompt has 42 or 638 text tokens. The negative prompt is empty in the short series and contains 192 tokens in the long diagnostic prompt. Conditioning is cached for measured jobs, with CFG 1.

| Runtime | 42 tokens (s) | 638 tokens (s) | Time increase |
|---|---:|---:|---:|
| Native ComfyUI | 16.257 | 19.745 | 21.46% |
| Krea2-SM75 | 13.946 | 16.935 | 21.43% |
| Turing W8A8 | 13.493 | 15.825 | 17.28% |

W8A8 saved 0.453 s relative to Krea2-SM75 with the shorter prompt and 1.111 s with the longer prompt. Its median RGB SSIM on the common seeds changed from 0.6883 to 0.5736 and its mean absolute RGB error from 17.07 to 24.11 (0–255 scale). Krea2-SM75 achieves SSIM 1.0 and zero RGB error for each tested prompt. These fidelity metrics compare outputs for each prompt against that prompt's own native reference.

![Matched-seed timing and fidelity at two prompt lengths](images/turbo-prompt-length.png)

The long-prompt traces confirm actual W8A8 and Sage execution on both the 638-token text sequence (20/20 Q/KV heads at the kernel input) and the 4670-token joint sequence (48/48 Q/KV heads). In the short Turbo series, W8A8's 42-token text-attention call used the standard fallback because the split-attention kernel requires at least 64 tokens. Our SM75 extension verified the 4670-token FP16 path. The full short-to-long data and per-seed fidelity are included under `prompt_length_comparison` in the evidence JSON.

## Reproduction

1. Install the extension using the [build instructions](../README.md#install-from-source) and obtain the exact model and VAE files listed in the [workflow table](../README.md#example-workflows). The [Quant Lab guide](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/reproduce.md#quantizing-original-weights) documents the W4A4 and INT8 conversion commands.
2. Load [the short workflow](../workflows/krea2-w4a4.json) or [the long workflow](../workflows/krea2-w4a4-long.json) in ComfyUI. For the Moody experiment, select the Moody W4A4 checkpoint instead. The workflow examples use standard ComfyUI nodes and the fixed benchmark seed.
3. Use a fresh ComfyUI process for each candidate and run a warm-up followed by the same measured seeds. Select the native reference using `KREA2_SM75_DISABLE=1` before launch. Use the same model, CLIP, VAE, prompts, dimensions, CFG and sampler for each comparison.
4. For the Turing Utils candidate, install its [public plugin and CUDA package](https://github.com/wjie98/comfyui-turing-utils/blob/0b5218fb38ea533bff02658c267ca69273e0cec2/README.md#installation) in the corresponding ComfyUI environment. With Krea2-SM75 disabled, replace the native diffusion loader with Load ConvRot DiT, choose the same checkpoint, set `force_int8_gemm=false`, and select `w8a8`, `sage` or `sdpa`.
5. Export your graph as API-format JSON and use the [portable matched-run recorder](https://github.com/Lotargo/sm75-quant-lab/blob/main/docs/reproduce.md#reproduce-an-ab-comparison-using-comfyui) for full-job times and decoded RGB comparisons. The evidence JSON contains the submitted stock API graphs for each recorded resolution, along with exact model filenames and file hashes.

Both supplied workflows were loaded through the native ComfyUI frontend, serialized to the API graph, re-imported and rendered. The decoded RGB hashes match the corresponding recorded native references. [Workflow verification](../workflows/verification.json).

Regenerate both English timing figures using `python benchmarks/plot.py` from the repository root with Matplotlib and NumPy installed.

The independent cloud series is documented in [Cloud validation](../README.md#cloud-validation). It adds matched T4 comparisons in Colab and Kaggle plus native execution of the converted checkpoints on L4. The [full cloud report](https://github.com/Lotargo/sm75-quant-lab/blob/main/evidence/cloud-validation-20261221.md) contains the separate per-worker data and reproduction details.
