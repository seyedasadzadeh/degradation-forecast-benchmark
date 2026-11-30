#!/usr/bin/env python3
"""
Build the real-world evaluation episodes from the processed NASA battery and
C-MAPSS FD001 CSVs in data/processed/.

Writes two CSVs with identical rows (one episode per row, columns t_000...):
  * real_degradation_episodes.csv                 - scaled like the synthetic corpus (used for evaluation)
  * real_degradation_episodes_non_normalized.csv  - original units (for plotting only)
plus per-episode metadata as JSON.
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

from src.ingestion import load_degradation_sources
from src.real_datasets import CMAPSSTurbofanHealthSource
from src.real_datasets import CMAPSSTurbofanSensorSource
from src.real_datasets import NASABatteryCapacitySource

DEFAULT_NASA_PATH = Path("data/processed/nasa_battery_capacity.csv")
DEFAULT_CMAPSS_PATH = Path("data/processed/cmapss_fd001_health.csv")
DEFAULT_CMAPSS_SENSOR_PATH = Path("data/processed/cmapss_fd001_sensor_degradation.csv")


def _save_episodes_csv(path, episodes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [f"t_{i:03d}" for i in range(episodes.shape[1])]
    np.savetxt(path, episodes.astype(np.float32), delimiter=",", header=",".join(columns), comments="")


def build_real_episodes(
    episode_length=120,
    nasa_path=DEFAULT_NASA_PATH,
    cmapss_path=DEFAULT_CMAPSS_PATH,
    cmapss_sensor_path=DEFAULT_CMAPSS_SENSOR_PATH,
    output_path=Path("real_degradation_episodes.csv"),
    raw_scale_output_path=Path("real_degradation_episodes_non_normalized.csv"),
    metadata_path=Path("artifacts/real_corpus_metadata.json"),
):
    missing = [str(p) for p in (nasa_path, cmapss_path, cmapss_sensor_path) if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing processed inputs: " + ", ".join(missing) + ". "
            "Create them with scripts/prepare_nasa_battery.py and scripts/prepare_cmapss.py."
        )

    sources = [
        NASABatteryCapacitySource(path=nasa_path, episode_length=episode_length),
        CMAPSSTurbofanHealthSource(path=cmapss_path, episode_length=episode_length),
        CMAPSSTurbofanSensorSource(path=cmapss_sensor_path, episode_length=episode_length),
    ]
    raw_scale_sources = [
        NASABatteryCapacitySource(path=nasa_path, episode_length=episode_length, normalize=False, direction="increasing"),
        CMAPSSTurbofanHealthSource(path=cmapss_path, episode_length=episode_length, normalize=False, direction="increasing"),
        CMAPSSTurbofanSensorSource(path=cmapss_sensor_path, episode_length=episode_length, normalize=False),
    ]

    episodes, metadata = load_degradation_sources(sources)
    raw_scale_episodes, _ = load_degradation_sources(raw_scale_sources)

    _save_episodes_csv(output_path, episodes)
    _save_episodes_csv(raw_scale_output_path, raw_scale_episodes)
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    counts = {s.name: sum(item["source_name"] == s.name for item in metadata) for s in sources}
    return episodes, raw_scale_episodes, metadata, counts


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode-length", type=int, default=120)
    parser.add_argument("--nasa-path", type=Path, default=DEFAULT_NASA_PATH)
    parser.add_argument("--cmapss-path", type=Path, default=DEFAULT_CMAPSS_PATH)
    parser.add_argument("--cmapss-sensor-path", type=Path, default=DEFAULT_CMAPSS_SENSOR_PATH)
    parser.add_argument("--output", type=Path, default=Path("real_degradation_episodes.csv"))
    parser.add_argument("--raw-scale-output", type=Path, default=Path("real_degradation_episodes_non_normalized.csv"))
    parser.add_argument("--metadata-output", type=Path, default=Path("artifacts/real_corpus_metadata.json"))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    episodes, _, metadata, counts = build_real_episodes(
        episode_length=args.episode_length,
        nasa_path=args.nasa_path,
        cmapss_path=args.cmapss_path,
        cmapss_sensor_path=args.cmapss_sensor_path,
        output_path=args.output,
        raw_scale_output_path=args.raw_scale_output,
        metadata_path=args.metadata_output,
    )
    print(f"Wrote {episodes.shape[0]} episodes x {episodes.shape[1]} steps to {args.output} {counts}")
    print(f"Wrote original-unit copy to {args.raw_scale_output}")
    print(f"Wrote metadata for {len(metadata)} episodes to {args.metadata_output}")


if __name__ == "__main__":
    main()
