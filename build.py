"""Build the SM75 CUDA libraries using PyTorch and CUTLASS."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cutlass", type=Path, required=True, help="Pinned CUTLASS source directory"
    )
    args = parser.parse_args()
    windows = os.name == "nt"
    if (not windows and sys.platform != "linux") or str(torch.__version__) != "2.13.0+cu130":
        raise RuntimeError("Use Windows or Linux with PyTorch 2.13.0+cu130")
    if not (args.cutlass / "include/cutlass/cutlass.h").is_file():
        raise FileNotFoundError("CUTLASS header tree not found")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA Toolkit 13.0 (nvcc) is required")
    if windows and not shutil.which("cl"):
        raise RuntimeError(
            "Use an x64 Visual Studio developer shell with CUDA Toolkit 13.0"
        )
    torch_root = Path(torch.__file__).resolve().parent
    common = [nvcc, "-arch=sm_75", "-std=c++20", "-O3", "--shared"]
    common += ["-Xcompiler", "/MD"] if windows else ["-Xcompiler=-fPIC"]
    grouped = common + [
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-Xptxas=-v",
        f"-I{torch_root / 'include'}",
        f"-I{args.cutlass.resolve() / 'include'}",
        f"-L{torch_root / 'lib'}",
        "-lc10",
        "-ltorch_cpu",
        "-lc10_cuda",
    ]
    if not windows:
        grouped += [
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            "-Xlinker=-rpath",
            f"-Xlinker={torch_root / 'lib'}",
        ]
    for command, name in [
        (grouped, "grouped"),
        (common + ["--fmad=false"], "edge"),
        (common + ["--fmad=false"], "blocks"),
    ]:
        target = ROOT / (f"{name}.dll" if windows else f"lib{name}_sm75.so")
        subprocess.run(
            [*command, str(ROOT / "cuda" / f"{name}.cu"), "-o", str(target)],
            check=True,
        )
        print(f"Built {target}")


if __name__ == "__main__":
    main()
