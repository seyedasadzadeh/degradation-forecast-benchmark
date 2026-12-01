#!/usr/bin/env python3
"""
Prepare the IEEE PHM 2014 Data Challenge PEM fuel cell ageing data for the real benchmark.

Two 5-cell stacks aged for about 1,000 h at constant current (FC1 steady, FC2 with current
ripple), by FCLAB (UBFC). Download "IEEE 2014 Data Challenge Data.7z" (CC BY 4.0) from
https://doi.org/10.17028/rd.lboro.3518141 and extract it into data/raw/fuel_cell/.

Output schema (one row per cell and hour):
    unit_id,hour,voltage

Each of the 5 cell voltages of a stack is one unit (10 units in total; cells of the same
stack share its operating history, so they are correlated). Only rows at the stack's normal
operating current are kept, which removes the open-circuit spikes during the weekly
characterisations; the voltage is then the mean over each hour (sub-mV resolution from 1 mV logging). The recovery jumps after
those characterisation stops (reversible degradation) are kept: they are the phenomenon.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

DEFAULT_RAW_DIR = Path("data/raw/fuel_cell/IEEE 2014 Data Challenge Data")
DEFAULT_OUTPUT = Path("data/processed/fuel_cell_voltage.csv")
STACKS = {"FC1": "FC1_Without_Ripples/FC1_Ageing_part*.csv", "FC2": "Full_FC2_With_Ripples/FC2_Ageing_part*.csv"}
CELLS = ["U1 (V)", "U2 (V)", "U3 (V)", "U4 (V)", "U5 (V)"]


def load_stack(raw_dir, pattern, current_tolerance=0.05):
    import pandas as pd

    files = sorted(Path(raw_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {raw_dir}.")
    frame = pd.concat([pd.read_csv(f, encoding="latin1") for f in files]).sort_values("Time (h)")
    current = frame["I (A)"]
    frame = frame[(current - current.median()).abs() <= current_tolerance * current.median()]
    return frame.groupby(np.floor(frame["Time (h)"]))[CELLS].mean()


def prepare_fuel_cell(raw_dir=DEFAULT_RAW_DIR, output_path=DEFAULT_OUTPUT):
    rows = []
    for stack, pattern in STACKS.items():
        hourly = load_stack(raw_dir, pattern)
        for cell in CELLS:
            unit = f"{stack}_{cell.split()[0]}"
            rows += [{"unit_id": unit, "hour": int(h), "voltage": float(v)} for h, v in hourly[cell].items()]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["unit_id", "hour", "voltage"])
        writer.writeheader()
        writer.writerows(rows)
    return output_path, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    output, rows = prepare_fuel_cell(args.raw_dir, args.output)
    print(f"Wrote {len(rows)} rows ({len({r['unit_id'] for r in rows})} cells) to {output}")


if __name__ == "__main__":
    main()
