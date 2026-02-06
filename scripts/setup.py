"""Post-install setup: install pyg-lib from the PyG wheel index.

uv cannot resolve pyg-lib from the PyG flat HTML index due to auth issues,
so this script installs it separately after `uv sync`.

Usage:
    uv sync && uv run python scripts/setup.py
"""

from __future__ import annotations

import subprocess
import sys


def main():
    try:
        import pyg_lib  # noqa: F401
        print("pyg-lib already installed.")
        return
    except (ImportError, OSError):
        # OSError catches broken native libs (e.g. WinError 127)
        print("pyg-lib missing or broken, reinstalling...")

    import torch
    torch_version = torch.__version__.split("+")[0]  # e.g. "2.8.0"
    major_minor_patch = torch_version  # e.g. "2.8.0"

    # Determine CUDA tag
    if torch.cuda.is_available():
        cuda_version = torch.version.cuda.replace(".", "")  # e.g. "121"
        device_tag = f"cu{cuda_version}"
    else:
        device_tag = "cpu"

    index_url = f"https://data.pyg.org/whl/torch-{major_minor_patch}+{device_tag}.html"
    print(f"Installing pyg-lib from {index_url}")

    import shutil
    uv_path = shutil.which("uv")
    if uv_path is None:
        raise RuntimeError("uv not found on PATH. Install it first.")

    subprocess.check_call([
        uv_path, "pip", "install", "pyg-lib", "--reinstall",
        "-f", index_url,
        "--python", sys.executable,
    ])

    # Verify
    import importlib
    importlib.invalidate_caches()
    try:
        import pyg_lib  # noqa: F401
        print(f"pyg-lib installed successfully: {pyg_lib.__version__}")
    except (ImportError, OSError) as e:
        print(f"WARNING: pyg-lib import failed after install ({e}). "
              "NeighborLoader sampling may not work.")


if __name__ == "__main__":
    main()
