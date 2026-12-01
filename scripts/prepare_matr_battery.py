#!/usr/bin/env python3
"""
Prepare the MIT-Stanford-Toyota fast-charging battery data (Severson et al. 2019, Nature
Energy) for the real benchmark: 124 commercial LFP/graphite cells (A123 APR18650M1A, 1.1 Ah)
cycled to 80% capacity under 72 fast-charging policies, 150-2,300 cycles each.

Download the three batch files from https://data.matr.io/1/ into data/raw/matr/:
    MATR_batch_20170512.mat  https://data.matr.io/1/api/v1/file/5c86c0b5fa2ede00015ddf66/download
    MATR_batch_20170630.mat  https://data.matr.io/1/api/v1/file/5c86bf13fa2ede00015ddd82/download
    MATR_batch_20180412.mat  https://data.matr.io/1/api/v1/file/5c86bd64fa2ede00015ddbb2/download

Output schema (one row per cell and kept cycle):
    cell_id,cycle,capacity,policy

Cleaning follows the authors' loader (github.com/rdbraatz/data-driven-prediction-of-battery-
cycle-life-before-capacity-degradation): five batch-1 cells continue in batch 2 and are
joined; batch-1 cells that never reached 80% and five noisy batch-3 cells are dropped.
Discharge capacities outside 0.5-1.2 Ah (instrument glitches) and points far from the
rolling median (interrupted cycles) are removed.

Requires h5py (pip install h5py).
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

DEFAULT_RAW_DIR = Path("data/raw/matr")
DEFAULT_OUTPUT = Path("data/processed/matr_lfp_capacity.csv")
BATCHES = {"b1": "MATR_batch_20170512.mat", "b2": "MATR_batch_20170630.mat", "b3": "MATR_batch_20180412.mat"}
CONTINUED = {"b1c0": "b2c7", "b1c1": "b2c8", "b1c2": "b2c9", "b1c3": "b2c15", "b1c4": "b2c16"}
DROPPED = {"b1c8", "b1c10", "b1c12", "b1c13", "b1c22", "b3c37", "b3c2", "b3c23", "b3c32", "b3c42", "b3c43"}


def read_batch(path, prefix):
    """{cell key: (discharge capacity per cycle, policy)} from one .mat (HDF5) batch file."""
    import h5py

    cells = {}
    with h5py.File(path, "r") as f:
        batch = f["batch"]
        for i in range(batch["summary"].shape[0]):
            summary = f[batch["summary"][i, 0]]
            capacity = np.asarray(summary["QDischarge"][()]).ravel()
            policy = "".join(chr(int(c)) for c in np.asarray(f[batch["policy_readable"][i, 0]][()]).ravel())
            cells[f"{prefix}c{i}"] = (capacity, policy)
    return cells


def clean_capacity(capacity, low=0.5, high=1.2, window=15, threshold=0.03):
    capacity = np.asarray(capacity, dtype=np.float64)
    cycles = np.arange(len(capacity))
    keep = np.isfinite(capacity) & (capacity > low) & (capacity < high)
    capacity, cycles = capacity[keep], cycles[keep]
    inliers = rolling_median_inliers(capacity, window=window, threshold=threshold)
    return cycles[inliers], capacity[inliers]


def prepare_matr(raw_dir=DEFAULT_RAW_DIR, output_path=DEFAULT_OUTPUT):
    cells = {}
    for prefix, name in BATCHES.items():
        cells.update(read_batch(Path(raw_dir) / name, prefix))
    for first, rest in CONTINUED.items():
        cap1, policy = cells[first]
        cells[first] = (np.concatenate([cap1, cells.pop(rest)[0]]), policy)
    rows = []
    for key, (capacity, policy) in cells.items():
        if key in DROPPED:
            continue
        cycles, capacity = clean_capacity(capacity)
        rows += [{"cell_id": key, "cycle": int(c), "capacity": float(q), "policy": policy}
                 for c, q in zip(cycles, capacity)]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["cell_id", "cycle", "capacity", "policy"])
        writer.writeheader()
        writer.writerows(rows)
    return output_path, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    output, rows = prepare_matr(args.raw_dir, args.output)
    print(f"Wrote {len(rows)} rows ({len({r['cell_id'] for r in rows})} cells) to {output}")


if __name__ == "__main__":
    main()
