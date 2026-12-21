# Attribution

This extension originated in [SM75 Quant Lab](https://github.com/Lotargo/sm75-quant-lab). The lab developed its own direct checkpoint conversion tooling and numerical verification for INT8 and W4A4 ConvRot, using the primitives provided by comfy-kitchen. The CUDA specialization in this extension uses PyTorch Memory Efficient Attention templates and NVIDIA CUTLASS. The templates are obtained separately.

- [PyTorch revision cf30153](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb) (BSD-3-Clause).
- [NVIDIA CUTLASS revision da5e086](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) (BSD-3-Clause).
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) provides standard model loading and workflow execution. [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) provides the native ConvRot operators and quantization primitives used in the lab.
- [ComfyUI Turing Utils](https://github.com/wjie98/comfyui-turing-utils/blob/0b5218fb38ea533bff02658c267ca69273e0cec2/README.md) is the independent implementation evaluated in the comparison. The examples and measurements were generated in the same local experiment environment.
- [Krea 2](https://huggingface.co/krea/Krea-2-Turbo) and its [ComfyUI model distribution](https://huggingface.co/Comfy-Org/Krea-2) provide the upstream architecture, model files, text encoder and VAE. The Moody Krea 2 Mix v4 and third-party Turbo v4 checkpoints and LoRA remain the work of their respective authors. Our conversion tools generate the tested native ConvRot representations from those source checkpoints.

The original extension source is licensed under Apache-2.0. External dependencies retain their respective licenses.
