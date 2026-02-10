"""Post-install setup: install pyg-lib from the PyG wheel index.

uv cannot resolve pyg-lib from the PyG flat HTML index due to auth issues,
so this script installs it separately after `uv sync`.

Usage:
    uv sync && uv run python scripts/setup.py
"""

from __future__ import annotations

import subprocess
import sys
from typing import List


def main():
    try:
        import pyg_lib  # noqa: F401
        print("pyg-lib already installed.")
        return
    except (ImportError, OSError):
        # OSError catches broken native libs (e.g. WinError 127)
        print("pyg-lib missing or broken, reinstalling...")

    import platform
    import torch

    torch_version = torch.__version__.split("+")[0]  # e.g. "2.8.0"
    platform_name = platform.system().lower()

    # Build PyG wheel index candidates. Prefer CUDA wheels only when torch
    # was built with CUDA support; runtime availability may be False.
    candidate_tags: List[str] = []
    if torch.version.cuda:
        cuda_version = torch.version.cuda.replace(".", "")  # e.g. "121"
        candidate_tags.append(f"cu{cuda_version}")
    candidate_tags.append("cpu")

    # Keep order stable while removing duplicates.
    candidate_tags = list(dict.fromkeys(candidate_tags))

    import shutil
    uv_path = shutil.which("uv")
    if uv_path is None:
        raise RuntimeError("uv not found on PATH. Install it first.")

    installed = False
    for device_tag in candidate_tags:
        index_url = f"https://data.pyg.org/whl/torch-{torch_version}+{device_tag}.html"
        print(f"Installing pyg-lib from {index_url}")
        try:
            subprocess.check_call([
                uv_path, "pip", "install", "pyg-lib", "--reinstall",
                "-f", index_url,
                "--python", sys.executable,
            ])
            installed = True
            break
        except subprocess.CalledProcessError:
            print(f"No compatible pyg-lib wheel found at {index_url}")

    if not installed:
        print(
            "WARNING: Could not install pyg-lib automatically. "
            "NeighborLoader sampling may not work."
        )
        if platform_name == "darwin":
            print(
                "On macOS, some torch/pyg-lib combinations may not have "
                "published wheels yet."
            )
        return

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
