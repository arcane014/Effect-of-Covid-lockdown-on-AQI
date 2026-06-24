"""
00_download.py -- Download the Kaggle dataset and populate data/stations/.

Run once before any other script:
    python src/00_download.py

Requires:
  - kagglehub installed  (pip install kagglehub)
  - Kaggle credentials at ~/.kaggle/kaggle.json
"""

import os
import shutil
import pathlib

import kagglehub

DATASET_SLUG = "omsandeeppatil/indian-aqi-stations"

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATIONS_DIR = ROOT / "data" / "stations"


def main():
    print(f"Downloading dataset '{DATASET_SLUG}' via kagglehub ...")
    cache_path = pathlib.Path(kagglehub.dataset_download(DATASET_SLUG))
    print(f"Downloaded to cache: {cache_path}")

    STATIONS_DIR.mkdir(parents=True, exist_ok=True)

    csv_count = 0
    for src in cache_path.rglob("*.csv"):
        # Preserve relative path so state subdirectories are kept
        rel = src.relative_to(cache_path)
        dst = STATIONS_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        csv_count += 1

    # stations.csv goes to data/ root (already committed, but update if newer)
    top_stations = STATIONS_DIR / "stations.csv"
    if top_stations.exists():
        root_stations = ROOT / "data" / "stations.csv"
        shutil.copy2(top_stations, root_stations)
        print(f"Updated data/stations.csv from download.")

    print(f"\nDone. {csv_count} CSV files copied to {STATIONS_DIR}")
    print("Next step: python src/01_preprocess.py")


if __name__ == "__main__":
    main()
