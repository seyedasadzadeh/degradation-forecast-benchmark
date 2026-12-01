#!/usr/bin/env python3
"""
Prepare a C-MAPSS turbofan run-to-failure subset (train_FD00x.txt) for the real benchmark.

Output schema (one row per engine and cycle):
    engine_id,cycle,sensor_degradation

The degradation signal is a composite of the sensors that drift as an engine degrades
(default: sensors 2, 3, 4, 7, 11, 12, 15, 17, 20, 21). For every engine, each sensor is
min-max scaled to [0, 1] and oriented so that degradation increases; the composite is
their mean, lightly smoothed with a centered moving average. Each sensor is oriented per
engine by the sign of its correlation with the cycle number: in FD003 the two fault modes
(HPC and fan degradation) move some sensors in opposite directions, so one orientation per
dataset would cancel the signal for one of the modes.

No running maximum is applied: it would turn sensor noise into flat plateaus followed by
jumps (staircases), which no forecaster can predict from the context.

Use the single-operating-condition subsets (FD001, FD003). FD002/FD004 mix six operating
conditions, which dominate the raw sensor values and would need per-condition
normalization first.

C-MAPSS also ships remaining-useful-life labels; those are a straight line by construction
and are deliberately not used as a benchmark signal.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


DEFAULT_SENSOR_NUMBERS = (2, 3, 4, 7, 11, 12, 15, 17, 20, 21)


def default_output(dataset_id):
    return Path(f"data/processed/cmapss_{dataset_id.lower()}_sensor_degradation.csv")


def load_cmapss_train(path):
    data = np.genfromtxt(path, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"{path} must contain at least unit and cycle columns.")
    return data


def _sensor_column(sensor_number):
    if sensor_number < 1:
        raise ValueError("sensor numbers are 1-based and must be positive.")
    return 4 + int(sensor_number)


def _moving_average(values, window):
    values = np.asarray(values, dtype=np.float64)
    window = int(window)
    if window <= 1 or values.size < 3:
        return values
    window = min(window, values.size)
    if window % 2 == 0:
        window -= 1
    if window <= 1:
        return values
    pad = window // 2
    padded = np.pad(values, pad_width=pad, mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(padded, kernel, mode="valid")


def orient_increasing(signal, cycles):
    """Flip `signal` if it falls over the run (negative correlation with the cycle number)."""
    corr = np.corrcoef(signal, cycles)[0, 1]
    return -signal if np.isfinite(corr) and corr < 0 else signal


def extract_sensor_degradation_rows(
    path,
    dataset_id="FD001",
    sensor_numbers=DEFAULT_SENSOR_NUMBERS,
    smooth_window=5,
):
    data = load_cmapss_train(path)
    max_column = data.shape[1] - 1
    sensor_columns = [_sensor_column(sensor_number) for sensor_number in sensor_numbers]
    missing = [
        sensor_number
        for sensor_number, column in zip(sensor_numbers, sensor_columns)
        if column > max_column
    ]
    if missing:
        raise ValueError(f"C-MAPSS file does not contain sensor columns: {missing}")

    engine_ids = data[:, 0].astype(int)
    cycles = data[:, 1].astype(int)

    rows = []
    for engine_id in np.unique(engine_ids):
        mask = engine_ids == engine_id
        order = np.argsort(cycles[mask])
        engine_cycles = cycles[mask][order]
        sensor_values = data[mask][:, sensor_columns][order]

        normalized_parts = []
        for sensor_idx in range(sensor_values.shape[1]):
            signal = sensor_values[:, sensor_idx]
            span = np.nanmax(signal) - np.nanmin(signal)
            if not np.isfinite(span) or span <= 1e-12:
                continue
            signal = orient_increasing(signal, engine_cycles)
            normalized_parts.append((signal - np.nanmin(signal)) / span)

        if not normalized_parts:
            continue

        degradation_index = np.nanmean(np.stack(normalized_parts, axis=0), axis=0)
        degradation_index = _moving_average(degradation_index, smooth_window)

        for cycle, degradation in zip(engine_cycles, degradation_index):
            rows.append(
                {
                    "engine_id": int(engine_id),
                    "cycle": int(cycle),
                    "sensor_degradation": float(degradation),
                    "dataset_id": dataset_id,
                }
            )
    return rows


def write_sensor_degradation_csv(rows, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: (row["engine_id"], row["cycle"]))

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["engine_id", "cycle", "sensor_degradation"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "engine_id": row["engine_id"],
                    "cycle": row["cycle"],
                    "sensor_degradation": row["sensor_degradation"],
                }
            )
    return output_path


def prepare_cmapss_sensor_degradation(
    train_path,
    output_path=None,
    dataset_id="FD001",
    sensor_numbers=DEFAULT_SENSOR_NUMBERS,
    smooth_window=5,
):
    rows = extract_sensor_degradation_rows(
        train_path,
        dataset_id=dataset_id,
        sensor_numbers=sensor_numbers,
        smooth_window=smooth_window,
    )
    if not rows:
        raise ValueError("No C-MAPSS sensor degradation rows were extracted.")
    return write_sensor_degradation_csv(rows, output_path or default_output(dataset_id)), rows


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-path", type=Path, required=True, help="Path to train_FD001.txt or train_FD003.txt.")
    parser.add_argument("--dataset-id", default="FD001", help="C-MAPSS subset id, e.g. FD001 or FD003.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output CSV path (default: data/processed/cmapss_<id>_sensor_degradation.csv).")
    parser.add_argument("--sensor", type=int, action="append", dest="sensors", help="1-based sensor number. Can be repeated.")
    parser.add_argument("--smooth-window", type=int, default=5, help="Centered moving-average window.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    output_path, rows = prepare_cmapss_sensor_degradation(
        train_path=args.train_path,
        output_path=args.output,
        dataset_id=args.dataset_id,
        sensor_numbers=tuple(args.sensors or DEFAULT_SENSOR_NUMBERS),
        smooth_window=args.smooth_window,
    )
    engine_count = len({row["engine_id"] for row in rows})
    print(f"Wrote {len(rows)} sensor degradation rows from {engine_count} engines to {output_path}")


if __name__ == "__main__":
    main()
