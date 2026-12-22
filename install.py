"""ComfyUI Manager install hook for ComfyUI-Krea2-SM75.

Attempts to build the SM75 CUDA libraries automatically when the required
toolchain is present. If prerequisites are missing, logs instructions and
exits 0 so ComfyUI continues safely with stock PyTorch execution.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CUTLASS_REPO = "https://github.com/NVIDIA/cutlass.git"
CUTLASS_COMMIT = "da5e086dab31d63815acafdac9a9c5893b1c69e2"
TARGET_TORCH = "2.13.0+cu130"


def expected_libs() -> list[Path]:
    names = (
        ("grouped.dll", "edge.dll", "blocks.dll")
        if os.name == "nt"
        else ("libgrouped_sm75.so", "libedge_sm75.so", "libblocks_sm75.so")
    )
    return [ROOT / name for name in names]


def check_environment() -> tuple[bool, list[str]]:
    issues: list[str] = []
    if os.name != "nt" and sys.platform != "linux":
        issues.append(f"Unsupported OS: {sys.platform} (requires Windows x64 or Linux x86_64)")
    try:
        import torch
    except ImportError:
        issues.append("PyTorch is not installed in the active Python environment")
        return False, issues

    if str(torch.__version__) != TARGET_TORCH:
        issues.append(
            f"PyTorch {torch.__version__} detected; pinned build requires {TARGET_TORCH}"
        )
    if not torch.cuda.is_available():
        issues.append("CUDA GPU is not available")
    elif torch.cuda.get_device_capability() != (7, 5):
        cap = torch.cuda.get_device_capability()
        issues.append(f"GPU compute capability {cap[0]}.{cap[1]} detected; kernels target SM75 (7.5)")

    if not shutil.which("nvcc"):
        issues.append("CUDA Toolkit 13.0 (nvcc) not found on PATH")
    if os.name == "nt" and not shutil.which("cl"):
        issues.append("MSVC compiler (cl.exe) not found; run from an x64 VS 2022 Developer PowerShell")
    cutlass_header = ROOT / "cutlass" / "include" / "cutlass" / "cutlass.h"
    if not cutlass_header.is_file() and not shutil.which("git"):
        issues.append("git not found on PATH (needed to fetch pinned CUTLASS)")
    return len(issues) == 0, issues


def ensure_cutlass() -> Path:
    cutlass = ROOT / "cutlass"
    header = cutlass / "include" / "cutlass" / "cutlass.h"
    if header.is_file():
        return cutlass
    if cutlass.exists():
        raise RuntimeError(f"{cutlass} exists but lacks include/cutlass/cutlass.h")
    print(f"[Krea2-SM75] Cloning pinned CUTLASS {CUTLASS_COMMIT[:7]}...")
    subprocess.run(["git", "clone", CUTLASS_REPO, str(cutlass)], check=True)
    subprocess.run(["git", "-C", str(cutlass), "checkout", CUTLASS_COMMIT], check=True)
    return cutlass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Inspect build status and prerequisites without modifying files",
    )
    args = parser.parse_args()

    libs = expected_libs()
    missing_libs = [p.name for p in libs if not p.is_file()]
    if not missing_libs:
        print("[Krea2-SM75] All SM75 CUDA libraries are already present.")
        return 0

    ok, issues = check_environment()
    if args.check:
        print(f"[Krea2-SM75] Missing libraries: {', '.join(missing_libs)}")
        if ok:
            print("[Krea2-SM75] Build prerequisites satisfied.")
        else:
            print("[Krea2-SM75] Build prerequisites missing:")
            for issue in issues:
                print(f"  - {issue}")
        return 0

    if not ok:
        print("[Krea2-SM75] Skipping automatic CUDA build; stock PyTorch execution remains active.")
        for issue in issues:
            print(f"  - {issue}")
        print("[Krea2-SM75] Build manually later with:")
        print(f"  git clone {CUTLASS_REPO} cutlass && git -C cutlass checkout {CUTLASS_COMMIT}")
        print("  python build.py --cutlass cutlass")
        return 0

    try:
        cutlass = ensure_cutlass()
        subprocess.run(
            [sys.executable, str(ROOT / "build.py"), "--cutlass", str(cutlass)],
            check=True,
        )
    except (subprocess.CalledProcessError, RuntimeError, OSError) as err:
        print(f"[Krea2-SM75] Automatic build did not complete: {err}")
        print("[Krea2-SM75] Stock PyTorch execution remains active. Build manually using README instructions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
