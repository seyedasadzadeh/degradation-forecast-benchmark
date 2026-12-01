#!/usr/bin/env python3
"""
Prepare CALCE CS2 battery cycling data (University of Maryland) for the real benchmark.

Download the cells from https://calce.umd.edu/battery-data (CS2_35 ... CS2_38, one zip
per cell) and unpack each into data/raw/calce/<cell>/. Every cell is a folder of Arbin
.xlsx exports; each file covers a few days of 1C (1.1 A) constant-current cycling.

Output schema (one row per cell and kept discharge cycle):
    cell_id,cycle,capacity

Per-cycle discharge capacity is the increase of the cumulative Discharge_Capacity(Ah)
column over the cycle. Files are ordered by their first timestamp, not by file name.
Cycles without a discharge are skipped, and partial or interrupted discharges (often a
cycle split across two files) are removed as outliers: points further than
`outlier_threshold` Ah below or above the rolling median of their neighbours.

Requires openpyxl (pip install openpyxl).
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion import rolling_median_inliers

DEFAULT_RAW_DIR = Path("data/raw/calce")
DEFAULT_OUTPUT = Path("data/processed/calce_cs2_capacity.csv")
DEFAULT_CELLS = ("CS2_35", "CS2_36", "CS2_37", "CS2_38")
MIN_DISCHARGE_CURRENT = 1.0  # A; CS2 cells are discharged at 1.1 A


def read_cell_cycles(cell_dir):
    """All discharge cycles of one cell in time order: arrays (capacity_ah, has_discharge)."""
    import pandas as pd

    parts = []
    for path in sorted(Path(cell_dir).glob("*.xlsx")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # openpyxl style warnings
            book = pd.ExcelFile(path)
            sheets = [name for name in book.sheet_names if name.startswith("Channel")]
            frame = pd.concat([pd.read_excel(book, name) for name in sheets])
        cycles = frame.groupby("Cycle_Index").agg(
            cumulative=("Discharge_Capacity(Ah)", "max"),
            min_current=("Current(A)", "min"),
            start=("Date_Time", "first"),
        )
        capacity = cycles["cumulative"].diff().fillna(cycles["cumulative"])
        parts.append(pd.DataFrame({
            "start": pd.to_datetime(cycles["start"]).to_numpy(),
            "capacity": capacity.to_numpy(),
            "has_discharge": (cycles["min_current"] <= -MIN_DISCHARGE_CURRENT).to_numpy(),
        }))
    if not parts:
        raise FileNotFoundError(f"No .xlsx files found in {cell_dir}.")
    table = pd.concat(parts).sort_values("start", kind="stable")
    return table["capacity"].to_numpy(dtype=np.float64), table["has_discharge"].to_numpy(dtype=bool)


def remove_outliers(values, window=15, threshold=0.04):
    """Boolean mask of points within `threshold` of the centered rolling median."""
    return rolling_median_inliers(values, window=window, threshold=threshold)


def extract_cell_rows(cell_dir, cell_id=None, outlier_window=15, outlier_threshold=0.04):
    cell_id = cell_id or Path(cell_dir).name
    capacity, has_discharge = read_cell_cycles(cell_dir)
    keep = has_discharge & (capacity > 0.05)
    capacity = capacity[keep]
    cycle_numbers = np.flatnonzero(keep)
    inliers = remove_outliers(capacity, window=outlier_window, threshold=outlier_threshold)
    return [
        {"cell_id": cell_id, "cycle": int(cycle), "capacity": float(value)}
        for cycle, value in zip(cycle_numbers[inliers], capacity[inliers])
    ]


def write_capacity_csv(rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["cell_id", "cycle", "capacity"])
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def prepare_calce_battery(raw_dir=DEFAULT_RAW_DIR, output_path=DEFAULT_OUTPUT, cells=DEFAULT_CELLS,
                          outlier_window=15, outlier_threshold=0.04):
    rows = []
    for cell in cells:
        rows.extend(extract_cell_rows(Path(raw_dir) / cell, cell, outlier_window, outlier_threshold))
    if not rows:
        raise ValueError("No CALCE capacity rows were extracted.")
    return write_capacity_csv(rows, output_path), rows


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Folder with one subfolder per cell.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cell", action="append", dest="cells", help="Cell folder name. Can be repeated.")
    parser.add_argument("--outlier-window", type=int, default=15)
    parser.add_argument("--outlier-threshold", type=float, default=0.04, help="Ah from the rolling median.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    output_path, rows = prepare_calce_battery(args.raw_dir, args.output, tuple(args.cells or DEFAULT_CELLS),
                                              args.outlier_window, args.outlier_threshold)
    counts = {}
    for row in rows:
        counts[row["cell_id"]] = counts.get(row["cell_id"], 0) + 1
    print(f"Wrote {len(rows)} capacity rows to {output_path}: {counts}")


if __name__ == "__main__":
    main()
