"""Build the SM75 CUDA libraries using PyTorch and CUTLASS."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cutlass", type=Path, required=True, help="Pinned CUTLASS source directory"
    )
    args = parser.parse_args()
    if os.name != "nt" or str(torch.__version__) != "2.13.0+cu130":
        raise RuntimeError("The verified build uses Windows and PyTorch 2.13.0+cu130")
    if not (args.cutlass / "include/cutlass/cutlass.h").is_file():
        raise FileNotFoundError("CUTLASS header tree not found")
    nvcc = shutil.which("nvcc")
    if not nvcc or not shutil.which("cl"):
        raise RuntimeError(
            "Use an x64 Visual Studio developer shell with CUDA Toolkit 13.0"
        )
    torch_root = Path(torch.__file__).resolve().parent
    common = [nvcc, "-arch=sm_75", "-std=c++20", "-O3", "--shared", "-Xcompiler", "/MD"]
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
    for command, name in [
        (grouped, "grouped"),
        (common + ["--fmad=false"], "edge"),
        (common + ["--fmad=false"], "blocks"),
    ]:
        target = ROOT / f"{name}.dll"
        subprocess.run(
            [*command, str(ROOT / "cuda" / f"{name}.cu"), "-o", str(target)],
            check=True,
        )
        print(f"Built {target}")


if __name__ == "__main__":
    main()
