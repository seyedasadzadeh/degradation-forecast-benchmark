#!/usr/bin/env python3
"""
Prepare the Virkler et al. (1979) fatigue crack growth data for the real benchmark.

68 replicate constant-amplitude tests on 2024-T3 aluminium: the number of load cycles at
which each specimen's crack reached 164 fixed lengths (9.0 -> 49.8 mm). The data ships with
the CRAN package BaPreStoPro (data/Virkler.RData, provided by E. J. Tuegel from
B. M. Hillberry's measurements):

    curl -LO https://cran.r-project.org/src/contrib/Archive/BaPreStoPro/BaPreStoPro_0.1.tar.gz
    tar -xzf BaPreStoPro_0.1.tar.gz -C data/raw/virkler

Output schema (one row per specimen and grid point):
    specimen_id,cycle,crack_length

The measurements are at fixed crack lengths, i.e. irregular in time, so each specimen is
re-gridded onto `n_points` equally spaced cycle counts (linear interpolation of crack length
against cycles) before it is resampled into an episode.

Requires the `rdata` package (pip install rdata).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

DEFAULT_RAW = Path("data/raw/virkler/BaPreStoPro/data/Virkler.RData")
DEFAULT_OUTPUT = Path("data/processed/virkler_crack_growth.csv")


def load_virkler(path=DEFAULT_RAW):
    """Returns crack lengths (164,) and cycles (164, 68)."""
    import warnings

    import rdata

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = rdata.read_rda(str(path))["Virkler"]
    return frame.iloc[:, 0].to_numpy(dtype=float), frame.iloc[:, 1:].to_numpy(dtype=float)


def regrid(crack_lengths, cycles, n_points=200):
    """Crack length on an equally spaced cycle grid from 0 to the specimen's final count."""
    grid = np.linspace(0, cycles[-1], n_points)
    return grid, np.interp(grid, cycles, crack_lengths)


def prepare_virkler(raw_path=DEFAULT_RAW, output_path=DEFAULT_OUTPUT, n_points=200):
    lengths, cycles = load_virkler(raw_path)
    rows = []
    for k in range(cycles.shape[1]):
        grid, crack = regrid(lengths, cycles[:, k], n_points)
        rows += [{"specimen_id": f"V{k + 1:02d}", "cycle": int(round(c)), "crack_length": float(a)}
                 for c, a in zip(grid, crack)]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["specimen_id", "cycle", "crack_length"])
        writer.writeheader()
        writer.writerows(rows)
    return output_path, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-points", type=int, default=200)
    args = parser.parse_args(argv)
    output, rows = prepare_virkler(args.raw_path, args.output, args.n_points)
    print(f"Wrote {len(rows)} rows ({len(rows) // args.n_points} specimens) to {output}")


if __name__ == "__main__":
    main()
