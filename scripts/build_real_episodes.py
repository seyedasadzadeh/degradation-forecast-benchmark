#!/usr/bin/env python3
"""
Build the real-world evaluation episodes from the processed CSVs in data/processed/.

Sources (one episode per unit):
  nasa_battery_capacity            NASA PCoE cells B0005/6/7/18, whole life resampled
  calce_cs2_battery_capacity       CALCE CS2_35..38, whole life resampled
  cmapss_fd001_sensor_degradation  C-MAPSS FD001 engines, last episode_length cycles before failure
  cmapss_fd003_sensor_degradation  C-MAPSS FD003 engines, last episode_length cycles before failure

Writes two CSVs with identical rows (one episode per row, columns t_000...):
  * real_degradation_episodes.csv                 - scaled like the synthetic corpus (used for evaluation)
  * real_degradation_episodes_non_normalized.csv  - original units (for plotting only)
plus per-episode metadata and build diagnostics (version, counts, SHA-256) as JSON.

Real episodes are evaluation data only; no model is trained on them.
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

from src.corpus_store import log_real_artifact, sha256_file
from src.ingestion import load_degradation_sources
from src.real_datasets import CALCEBatteryCapacitySource
from src.real_datasets import CMAPSSTurbofanSensorSource
from src.real_datasets import NASABatteryCapacitySource

# v1: NASA (truncated to 132 cycles) + C-MAPSS FD001 RUL-label "health" (straight lines) + C-MAPSS
#     FD001 sensor composite with a running maximum (staircases), first 128 cycles of each engine.
# v2: RUL label dropped; sensor composite without running maximum, last cycles before failure;
#     C-MAPSS FD003 and CALCE CS2 batteries added; batteries resampled over their whole life.
REAL_DATA_VERSION = 2

PROCESSED = Path("data/processed")
DEFAULT_PATHS = {
    "nasa": PROCESSED / "nasa_battery_capacity.csv",
    "calce": PROCESSED / "calce_cs2_capacity.csv",
    "cmapss_fd001": PROCESSED / "cmapss_fd001_sensor_degradation.csv",
    "cmapss_fd003": PROCESSED / "cmapss_fd003_sensor_degradation.csv",
}
PREPARE_HINT = {
    "nasa": "scripts/prepare_nasa_battery.py",
    "calce": "scripts/prepare_calce_battery.py",
    "cmapss_fd001": "scripts/prepare_cmapss.py --dataset-id FD001",
    "cmapss_fd003": "scripts/prepare_cmapss.py --dataset-id FD003",
}


def make_sources(paths, episode_length, normalize=True):
    """The real sources in benchmark order. normalize=False keeps original units (batteries in Ah,
    oriented as capacity; C-MAPSS as its 0-1 composite)."""
    battery_direction = {} if normalize else {"direction": "increasing"}
    return [
        NASABatteryCapacitySource(path=paths["nasa"], episode_length=episode_length, normalize=normalize,
                                  **battery_direction),
        CALCEBatteryCapacitySource(path=paths["calce"], episode_length=episode_length, normalize=normalize,
                                   **battery_direction),
        CMAPSSTurbofanSensorSource(path=paths["cmapss_fd001"], episode_length=episode_length, normalize=normalize),
        CMAPSSTurbofanSensorSource(path=paths["cmapss_fd003"], episode_length=episode_length, normalize=normalize,
                                   name="cmapss_fd003_sensor_degradation"),
    ]


def _save_episodes_csv(path, episodes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [f"t_{i:03d}" for i in range(episodes.shape[1])]
    np.savetxt(path, episodes.astype(np.float32), delimiter=",", header=",".join(columns), comments="")


def build_real_episodes(
    episode_length=120,
    paths=None,
    output_path=Path("real_degradation_episodes.csv"),
    raw_scale_output_path=Path("real_degradation_episodes_non_normalized.csv"),
    metadata_path=Path("artifacts/real_corpus_metadata.json"),
    diagnostics_path=Path("artifacts/real_corpus_diagnostics.json"),
):
    paths = {**DEFAULT_PATHS, **(paths or {})}
    missing = [f"{paths[key]} (create it with {PREPARE_HINT[key]})" for key in paths if not Path(paths[key]).exists()]
    if missing:
        raise FileNotFoundError("Missing processed inputs: " + "; ".join(missing))

    sources = make_sources(paths, episode_length)
    episodes, metadata = load_degradation_sources(sources)
    raw_scale_episodes, _ = load_degradation_sources(make_sources(paths, episode_length, normalize=False))

    _save_episodes_csv(output_path, episodes)
    _save_episodes_csv(raw_scale_output_path, raw_scale_episodes)
    for path, payload in [(metadata_path, metadata)]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    counts = {s.name: sum(item["source_name"] == s.name for item in metadata) for s in sources}
    diagnostics = {
        "real_data_version": REAL_DATA_VERSION,
        "episodes_sha256": sha256_file(output_path),
        "n_episodes": int(episodes.shape[0]),
        "episode_length": int(episodes.shape[1]),
        "counts": counts,
        "sources": {s.name: {"path": str(s.path), "alignment": s.alignment, "citation": s.citation} for s in sources},
    }
    Path(diagnostics_path).parent.mkdir(parents=True, exist_ok=True)
    Path(diagnostics_path).write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return episodes, raw_scale_episodes, metadata, diagnostics


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode-length", type=int, default=120)
    for key, path in DEFAULT_PATHS.items():
        parser.add_argument(f"--{key.replace('_', '-')}-path", type=Path, default=path, dest=f"{key}_path")
    parser.add_argument("--output", type=Path, default=Path("real_degradation_episodes.csv"))
    parser.add_argument("--raw-scale-output", type=Path, default=Path("real_degradation_episodes_non_normalized.csv"))
    parser.add_argument("--metadata-output", type=Path, default=Path("artifacts/real_corpus_metadata.json"))
    parser.add_argument("--diagnostics-output", type=Path, default=Path("artifacts/real_corpus_diagnostics.json"))
    parser.add_argument("--wandb", action="store_true",
                        help="Upload the episodes as a new version of the W&B 'real-episodes' dataset artifact.")
    parser.add_argument("--wandb-project", default="degradation-forecast-benchmark")
    parser.add_argument("--description", default="", help="Description stored with the W&B artifact.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    episodes, _, metadata, diagnostics = build_real_episodes(
        episode_length=args.episode_length,
        paths={key: getattr(args, f"{key}_path") for key in DEFAULT_PATHS},
        output_path=args.output,
        raw_scale_output_path=args.raw_scale_output,
        metadata_path=args.metadata_output,
        diagnostics_path=args.diagnostics_output,
    )
    print(f"Wrote {episodes.shape[0]} episodes x {episodes.shape[1]} steps to {args.output} {diagnostics['counts']}")
    print(f"Wrote original-unit copy to {args.raw_scale_output}")
    print(f"Wrote metadata for {len(metadata)} episodes to {args.metadata_output}, diagnostics to {args.diagnostics_output}")
    print(f"Real data version {REAL_DATA_VERSION}, sha256 {diagnostics['episodes_sha256']}")
    if args.wandb:
        artifact = log_real_artifact(
            args.output, [args.raw_scale_output, args.metadata_output, args.diagnostics_output],
            project=args.wandb_project, description=args.description,
            artifact_metadata={k: v for k, v in diagnostics.items() if k != "sources"},
            aliases=[f"real-v{REAL_DATA_VERSION}"],
        )
        print(f"Uploaded {artifact.name}")


if __name__ == "__main__":
    main()
