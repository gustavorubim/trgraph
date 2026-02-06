"""Download Elliptic++ and DGraphFin datasets.

Usage:
    uv run python scripts/download_data.py                 # download both
    uv run python scripts/download_data.py --elliptic      # Elliptic++ only
    uv run python scripts/download_data.py --dgraphfin     # DGraphFin only
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ELLIPTIC_DIR = PROJECT_ROOT / "data" / "elliptic"
DGRAPHFIN_DIR = PROJECT_ROOT / "data" / "dgraphfin"

ELLIPTIC_GDRIVE_FOLDER = "https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l"

ELLIPTIC_REQUIRED_FILES = [
    "txs_features.csv",
    "txs_classes.csv",
    "txs_edgelist.csv",
    "wallets_features.csv",
    "wallets_classes.csv",
    "AddrAddr_edgelist.csv",
]

ELLIPTIC_OPTIONAL_FILES = [
    "AddrTx_edgelist.csv",
    "TxAddr_edgelist.csv",
]


def _ensure_gdown():
    """Verify gdown is available (should be installed via uv add gdown)."""
    try:
        import gdown  # noqa: F401
    except ImportError:
        print("gdown not installed. Run: uv add gdown")
        sys.exit(1)


def download_elliptic():
    """Download Elliptic++ dataset from Google Drive."""
    print("=" * 60)
    print("Downloading Elliptic++ dataset")
    print("=" * 60)

    # Check if already downloaded
    existing = [f for f in ELLIPTIC_REQUIRED_FILES if (ELLIPTIC_DIR / f).exists()]
    if len(existing) == len(ELLIPTIC_REQUIRED_FILES):
        print(f"All required files already exist in {ELLIPTIC_DIR}, skipping.")
        return

    _ensure_gdown()
    import gdown

    ELLIPTIC_DIR.mkdir(parents=True, exist_ok=True)

    # Download entire folder
    print(f"Downloading from Google Drive folder to {ELLIPTIC_DIR}...")
    print("(This may take a few minutes depending on connection speed)")

    gdown.download_folder(
        url=ELLIPTIC_GDRIVE_FOLDER,
        output=str(ELLIPTIC_DIR),
        quiet=False,
        use_cookies=False,
    )

    # gdown may create a subfolder — flatten if needed
    for subdir in ELLIPTIC_DIR.iterdir():
        if subdir.is_dir():
            for f in subdir.iterdir():
                dest = ELLIPTIC_DIR / f.name
                if not dest.exists():
                    shutil.move(str(f), str(dest))
            # Remove empty subfolder
            if not any(subdir.iterdir()):
                subdir.rmdir()

    # Verify
    missing = [f for f in ELLIPTIC_REQUIRED_FILES if not (ELLIPTIC_DIR / f).exists()]
    if missing:
        print(f"WARNING: Missing files: {missing}")
        print("You may need to download them manually from:")
        print(f"  {ELLIPTIC_GDRIVE_FOLDER}")
    else:
        print(f"Elliptic++ download complete. Files in {ELLIPTIC_DIR}")


def download_dgraphfin():
    """Download DGraphFin dataset from Kaggle."""
    print("=" * 60)
    print("Downloading DGraphFin dataset")
    print("=" * 60)

    raw_dir = DGRAPHFIN_DIR / "raw"

    # Check if already downloaded
    npz_files = list(DGRAPHFIN_DIR.rglob("*.npz"))
    if npz_files:
        print(f"DGraphFin already exists at {npz_files[0]}, skipping.")
        return

    raw_dir.mkdir(parents=True, exist_ok=True)

    # Try kaggle CLI
    kaggle_available = shutil.which("kaggle") is not None
    if not kaggle_available:
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "kaggle"],
                stdout=subprocess.DEVNULL,
            )
            kaggle_available = True
        except subprocess.CalledProcessError:
            pass

    if kaggle_available:
        kaggle_creds = Path.home() / ".kaggle" / "kaggle.json"
        if kaggle_creds.exists():
            print("Downloading from Kaggle...")
            try:
                subprocess.check_call(
                    ["kaggle", "datasets", "download", "-d", "gahoiambuj/dgraphfin", "-p", str(raw_dir)],
                )
                # Extract
                for zf in raw_dir.glob("*.zip"):
                    print(f"Extracting {zf}...")
                    with zipfile.ZipFile(zf, "r") as z:
                        z.extractall(raw_dir)
                    zf.unlink()

                npz_files = list(DGRAPHFIN_DIR.rglob("*.npz"))
                if npz_files:
                    print(f"DGraphFin download complete. File: {npz_files[0]}")
                    return
            except subprocess.CalledProcessError:
                print("Kaggle download failed, falling back to manual instructions.")
        else:
            print("Kaggle credentials not found at ~/.kaggle/kaggle.json")

    # Fallback: manual instructions
    print()
    print("DGraphFin requires manual download. Two options:")
    print()
    print("Option A — Kaggle (recommended):")
    print("  1. Get API key from https://www.kaggle.com/settings")
    print("  2. Place kaggle.json in ~/.kaggle/")
    print("  3. Run: kaggle datasets download -d gahoiambuj/dgraphfin")
    print(f"  4. Extract to {raw_dir}/")
    print()
    print("Option B — Official site:")
    print("  1. Visit https://dgraph.xinye.com")
    print("  2. Download DGraphFin.zip")
    print(f"  3. Extract to {raw_dir}/")
    print()


def main():
    parser = argparse.ArgumentParser(description="Download datasets")
    parser.add_argument("--elliptic", action="store_true", help="Download Elliptic++ only")
    parser.add_argument("--dgraphfin", action="store_true", help="Download DGraphFin only")
    args = parser.parse_args()

    # If neither flag set, download both
    do_both = not args.elliptic and not args.dgraphfin

    if do_both or args.elliptic:
        download_elliptic()
        print()

    if do_both or args.dgraphfin:
        download_dgraphfin()


if __name__ == "__main__":
    main()
