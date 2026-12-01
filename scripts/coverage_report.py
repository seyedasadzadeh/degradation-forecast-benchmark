#!/usr/bin/env python3
"""
How well does the synthetic training corpus cover each real source?

Every benchmark window (80-point context + 30-point horizon) is scaled by its context like
the models do, and compared with its nearest neighbour among synthetic training windows
(mean absolute difference over the 110 points, a random subset of the corpus). The same is
done for held-out synthetic test windows, which sets the scale of "in distribution".

coverage ratio = median nearest-neighbour distance of the source / that of synthetic test.
About 1 means the source looks like something the corpus contains; much larger means the
models are asked about shapes they were never shown. Also reported: coverage of the context
alone (80 points) and the share of windows farther than 95% of the synthetic test windows.

Writes artifacts/coverage_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmark import CONTEXT_WINDOW, HORIZON, SEED, load_benchmark_data, real_episodes_by_source
from src.patch_tokenizer import normalize_windows, sliding_windows

OUTPUT = Path("artifacts/coverage_report.json")


def windows(episodes):
    norm, _ = normalize_windows(sliding_windows(episodes, CONTEXT_WINDOW + HORIZON), CONTEXT_WINDOW)
    return norm.astype(np.float32)


def nearest_distance(queries, reference, chunk=256):
    """Mean absolute difference to the nearest reference row, for every query row."""
    out = np.empty(len(queries), dtype=np.float32)
    for start in range(0, len(queries), chunk):
        block = queries[start:start + chunk]
        out[start:start + chunk] = np.abs(block[:, None, :] - reference[None, :, :]).mean(axis=2).min(axis=1)
    return out


def coverage_report(n_reference=20_000, n_test=2_000, seed=SEED):
    rng = np.random.default_rng(seed)
    data = load_benchmark_data()
    train = windows(data["train"])
    reference = train[rng.choice(len(train), size=min(n_reference, len(train)), replace=False)]
    test = windows(data["test"])
    test = test[rng.choice(len(test), size=min(n_test, len(test)), replace=False)]

    def scores(w):
        return nearest_distance(w, reference), nearest_distance(w[:, :CONTEXT_WINDOW], reference[:, :CONTEXT_WINDOW])

    test_full, test_ctx = scores(test)
    p95 = float(np.percentile(test_full, 95))
    report = {"reference_windows": len(reference), "synthetic_test": {
        "median_nn_distance": float(np.median(test_full)), "coverage_ratio": 1.0, "context_coverage_ratio": 1.0,
        "share_beyond_test_p95": 0.05}}
    for name, episodes in real_episodes_by_source(data["real"]).items():
        full, ctx = scores(windows(episodes))
        report[name] = {
            "windows": int(len(full)),
            "median_nn_distance": float(np.median(full)),
            "coverage_ratio": float(np.median(full) / np.median(test_full)),
            "context_coverage_ratio": float(np.median(ctx) / np.median(test_ctx)),
            "share_beyond_test_p95": float(np.mean(full > p95)),
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-reference", type=int, default=20_000)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    report = coverage_report(args.n_reference)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"{'source':16s} {'windows':>7s} {'coverage':>8s} {'context':>8s} {'beyond p95':>10s}")
    for name, r in report.items():
        if isinstance(r, dict):
            print(f"{name:16s} {r.get('windows', ''):>7} {r['coverage_ratio']:8.2f} {r['context_coverage_ratio']:8.2f} "
                  f"{r['share_beyond_test_p95']:10.0%}")


if __name__ == "__main__":
    main()
