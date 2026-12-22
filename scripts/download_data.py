"""Download the Reddit Mental Health Dataset (RMHD) from Kaggle into data/.

Usage:
    python scripts/download_data.py                 # labelled data only (~1 MB)
    python scripts/download_data.py --all           # full dataset (large, several GB)

Credentials: see the README ("How to download the data"). The script never
reads or prints your token itself; the Kaggle library loads it from
~/.kaggle/kaggle.json, ~/.kaggle/access_token or the KAGGLE_API_TOKEN variable.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

DATASET = "entenam/reddit-mental-health-dataset"
LABELLED_FILES = [
    "Original Reddit Data/Labelled Data/LD DA 1.csv",
    "Original Reddit Data/Labelled Data/LD EL1.csv",
    "Original Reddit Data/Labelled Data/LD PF1.csv",
    "Original Reddit Data/Labelled Data/LD TS 1.csv",
]
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "rmhd"


def get_api():
    """Return an authenticated KaggleApi, or exit with setup instructions."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit('Kaggle package missing. Run: pip install -e ".[data]"')

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as err:  # the library raises different types across versions
        sys.exit(f"Kaggle authentication failed ({err}). See README: 'How to download the data'.")
    return api


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="download the full dataset")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    args = parser.parse_args()

    api = get_api()

    if args.all:
        args.out.mkdir(parents=True, exist_ok=True)
        print(f"Downloading full dataset {DATASET} -> {args.out} (this is large)...")
        api.dataset_download_files(DATASET, path=str(args.out), unzip=True, quiet=False)
    else:
        for file_name in LABELLED_FILES:
            target = args.out / Path(file_name).parent
            target.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {file_name}")
            api.dataset_download_file(DATASET, file_name, path=str(target), quiet=True)
            # Kaggle may zip single files; unzip if so.
            for zipped in target.glob("*.zip"):
                with zipfile.ZipFile(zipped) as zf:
                    zf.extractall(target)
                zipped.unlink()

    print(f"Done. Data is in {args.out} (git-ignored).")


if __name__ == "__main__":
    main()
