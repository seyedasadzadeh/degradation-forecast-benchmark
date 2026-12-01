#!/usr/bin/env python3
"""
Prepare the Tongji battery ageing data (Zhu et al. 2022, Nature Communications 13, 2261) for
the real benchmark: 130 commercial 18650 cells, NCA (Dataset_1), NCM (Dataset_2) and NCM+NCA
blend (Dataset_3), cycled at 25, 35 and 45 °C with different charge/discharge rates.

Download the three dataset zips (CC BY 4.0) from https://doi.org/10.5281/zenodo.6405084 and
unpack them into data/raw/tongji/extracted/. Each CSV is one cell, named CY<T>-<charge>_<discharge>-#<n>.

Output schema (one row per cell and kept cycle):
    cell_id,cycle,capacity

Per-cycle discharge capacity is the maximum of "Q discharge/mA.h" within the cycle (in Ah).
Cycles below half the cell's median capacity (incomplete cycles) and points further than 2%
of the median capacity from the rolling median (interrupted cycles) are removed.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion import rolling_median_inliers

DEFAULT_RAW_DIR = Path("data/raw/tongji/extracted")
DEFAULT_OUTPUT = Path("data/processed/tongji_capacity.csv")
CHEMISTRY = {"Dataset_1_NCA_battery": "NCA", "Dataset_2_NCM_battery": "NCM", "Dataset_3_NCM_NCA_battery": "NCM+NCA"}


def cell_capacity(path):
    """(cycle numbers, discharge capacity in Ah) of one cell CSV."""
    import pandas as pd

    frame = pd.read_csv(path, usecols=["Q discharge/mA.h", "cycle number"])
    per_cycle = frame.groupby("cycle number")["Q discharge/mA.h"].max() / 1000.0
    return per_cycle.index.to_numpy(dtype=int), per_cycle.to_numpy(dtype=float)


def clean(cycles, capacity, window=15, relative_threshold=0.02):
    median = np.median(capacity)
    keep = np.isfinite(capacity) & (capacity > 0.5 * median)
    cycles, capacity = cycles[keep], capacity[keep]
    inliers = rolling_median_inliers(capacity, window=window, threshold=relative_threshold * median)
    return cycles[inliers], capacity[inliers]


def prepare_tongji(raw_dir=DEFAULT_RAW_DIR, output_path=DEFAULT_OUTPUT):
    rows = []
    for path in sorted(Path(raw_dir).glob("*/*.csv")):
        chemistry = CHEMISTRY.get(path.parent.name, path.parent.name)
        cycles, capacity = clean(*cell_capacity(path))
        cell_id = f"{chemistry}_{path.stem}"
        rows += [{"cell_id": cell_id, "cycle": int(c), "capacity": float(q)} for c, q in zip(cycles, capacity)]
    if not rows:
        raise FileNotFoundError(f"No cell CSVs found under {raw_dir}/<dataset>/.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["cell_id", "cycle", "capacity"])
        writer.writeheader()
        writer.writerows(rows)
    return output_path, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    output, rows = prepare_tongji(args.raw_dir, args.output)
    print(f"Wrote {len(rows)} rows ({len({r['cell_id'] for r in rows})} cells) to {output}")


if __name__ == "__main__":
    main()
