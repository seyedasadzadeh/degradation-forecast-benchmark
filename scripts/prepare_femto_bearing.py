#!/usr/bin/env python3
"""
Prepare the FEMTO-ST / PRONOSTIA bearing run-to-failure data (IEEE PHM 2012 challenge) for
the real benchmark.

17 bearings were run to failure under accelerated load (3 operating conditions); every 10 s a
0.1 s vibration snapshot (2,560 samples at 25.6 kHz) was recorded. Download
"10. FEMTO Bearing.zip" from the NASA PCoE repository
(https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip) and unpack it, including
the inner zips, into data/raw/femto/extracted/. The complete runs are Learning_set (6
bearings) and Full_Test_Set (11); Test_set holds truncated copies and is not used.

Output schema (one row per bearing and block):
    bearing_id,block,vibration_rms

The health indicator is the RMS of the horizontal acceleration of each snapshot, averaged over
consecutive snapshots into about `n_blocks` blocks per bearing (bearings with fewer snapshots
keep one block per snapshot). Increasing vibration means degradation.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

DEFAULT_RAW_DIR = Path("data/raw/femto/extracted")
DEFAULT_OUTPUT = Path("data/processed/femto_bearing_rms.csv")
COMPLETE_SETS = ("Learning_set", "Full_Test_Set")


def snapshot_rms(path):
    """RMS of the horizontal acceleration (5th column) of one acc_*.csv snapshot."""
    with open(path, encoding="utf-8") as f:
        first = f.readline()
    delimiter = ";" if ";" in first else ","
    data = np.loadtxt(path, delimiter=delimiter, usecols=(4,))
    return float(np.sqrt(np.mean(data ** 2)))


def bearing_dirs(raw_dir):
    dirs = {}
    for set_name in COMPLETE_SETS:
        for d in sorted(Path(raw_dir).rglob(f"{set_name}/Bearing*")):
            if d.is_dir():
                dirs[d.name] = d
    return dirs


def block_means(values, n_blocks):
    values = np.asarray(values, dtype=np.float64)
    size = max(1, len(values) // n_blocks)
    usable = len(values) - len(values) % size
    return values[:usable].reshape(-1, size).mean(axis=1)


def prepare_femto(raw_dir=DEFAULT_RAW_DIR, output_path=DEFAULT_OUTPUT, n_blocks=240):
    rows = []
    for bearing, directory in bearing_dirs(raw_dir).items():
        files = sorted(directory.glob("acc_*.csv"))
        rms = block_means([snapshot_rms(f) for f in files], n_blocks)
        rows += [{"bearing_id": bearing, "block": i, "vibration_rms": float(v)} for i, v in enumerate(rms)]
    if not rows:
        raise FileNotFoundError(f"No {COMPLETE_SETS} bearing folders under {raw_dir}.")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["bearing_id", "block", "vibration_rms"])
        writer.writeheader()
        writer.writerows(rows)
    return output_path, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-blocks", type=int, default=240)
    args = parser.parse_args(argv)
    output, rows = prepare_femto(args.raw_dir, args.output, args.n_blocks)
    print(f"Wrote {len(rows)} rows ({len({r['bearing_id'] for r in rows})} bearings) to {output}")


if __name__ == "__main__":
    main()
