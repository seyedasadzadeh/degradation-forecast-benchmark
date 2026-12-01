#!/usr/bin/env python3
"""
Build the real-world evaluation episodes from the processed CSVs in data/processed/.

Sources (one episode per unit):
  nasa_battery_capacity            NASA PCoE cells B0005/6/7/18, whole life resampled
  calce_cs2_battery_capacity       CALCE CS2_35..38, whole life resampled
  matr_lfp_battery_capacity        MIT-Stanford-Toyota LFP cells (Severson 2019), whole life resampled
  tongji_battery_capacity          Tongji NCA / NCM / NCA+NCM cells (Zhu 2022), whole life resampled
  cmapss_fd001_sensor_degradation  C-MAPSS FD001 engines, last episode_length cycles before failure
  cmapss_fd003_sensor_degradation  C-MAPSS FD003 engines, last episode_length cycles before failure
  virkler_crack_growth             Virkler 1979 fatigue cracks, whole test resampled
  phm2014_fuel_cell_voltage        PHM 2014 fuel-cell stacks, each cell's voltage, whole test resampled
  femto_bearing_vibration          FEMTO/PRONOSTIA bearings, vibration RMS, whole life resampled

Each episode's metadata records whether its phenomenon is covered by the synthetic corpus and
which corpus mechanisms were designed after looking at its source (provenance; a source that
motivated nothing is "blind").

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
from src.real_datasets import (
    CALCEBatteryCapacitySource,
    CMAPSSTurbofanSensorSource,
    FEMTOBearingSource,
    FuelCellVoltageSource,
    MATRBatteryCapacitySource,
    NASABatteryCapacitySource,
    TongjiBatteryCapacitySource,
    VirklerCrackGrowthSource,
)

# v1: NASA (truncated to 132 cycles) + C-MAPSS FD001 RUL-label "health" (straight lines) + C-MAPSS
#     FD001 sensor composite with a running maximum (staircases), first 128 cycles of each engine.
# v2: RUL label dropped; sensor composite without running maximum, last cycles before failure;
#     C-MAPSS FD003 and CALCE CS2 batteries added; batteries resampled over their whole life.
# v3: + MIT-Stanford-Toyota LFP cells (Severson 2019), Tongji NCA/NCM cells (Zhu 2022), Virkler
#     fatigue cracks, PHM 2014 fuel cells, FEMTO bearings; coverage tags and provenance per source.
REAL_DATA_VERSION = 3

PROCESSED = Path("data/processed")
# key: (source class, processed CSV, prepare command, extra constructor arguments)
SOURCES = {
    "nasa": (NASABatteryCapacitySource, "nasa_battery_capacity.csv", "scripts/prepare_nasa_battery.py", {}),
    "calce": (CALCEBatteryCapacitySource, "calce_cs2_capacity.csv", "scripts/prepare_calce_battery.py", {}),
    "matr": (MATRBatteryCapacitySource, "matr_lfp_capacity.csv", "scripts/prepare_matr_battery.py", {}),
    "tongji": (TongjiBatteryCapacitySource, "tongji_capacity.csv", "scripts/prepare_tongji_battery.py", {}),
    "cmapss_fd001": (CMAPSSTurbofanSensorSource, "cmapss_fd001_sensor_degradation.csv",
                     "scripts/prepare_cmapss.py --dataset-id FD001", {}),
    "cmapss_fd003": (CMAPSSTurbofanSensorSource, "cmapss_fd003_sensor_degradation.csv",
                     "scripts/prepare_cmapss.py --dataset-id FD003", {"name": "cmapss_fd003_sensor_degradation"}),
    "virkler": (VirklerCrackGrowthSource, "virkler_crack_growth.csv", "scripts/prepare_virkler.py", {}),
    "fuel_cell": (FuelCellVoltageSource, "fuel_cell_voltage.csv", "scripts/prepare_fuel_cell.py", {}),
    "femto": (FEMTOBearingSource, "femto_bearing_rms.csv", "scripts/prepare_femto_bearing.py", {}),
}
DEFAULT_PATHS = {key: PROCESSED / csv_name for key, (_, csv_name, _, _) in SOURCES.items()}

# Is the source's phenomenon represented in the synthetic corpus (generator v3), and which
# corpus mechanisms were added *because of* this source? A source that motivated a mechanism
# is partly "seen"; sources with no entry are blind (nothing was designed after looking at them).
COVERAGE = {
    "nasa_battery_capacity": "covered",
    "calce_cs2_battery_capacity": "covered",
    "matr_lfp_battery_capacity": "covered",
    "tongji_battery_capacity": "covered",
    "cmapss_fd001_sensor_degradation": "covered",
    "cmapss_fd003_sensor_degradation": "covered",
    "virkler_crack_growth": "covered",
    "phm2014_fuel_cell_voltage": "covered",
    "femto_bearing_vibration": "partly",  # hidden onset yes; the final abrupt surge is often a few points
}
MOTIVATED_MECHANISMS = {
    "nasa_battery_capacity": ["battery_rest_recovery"],
    "calce_cs2_battery_capacity": ["accelerating_to_failure", "battery_multi_stage_fade"],
    "cmapss_fd001_sensor_degradation": ["accelerating_to_failure", "two_stage_hidden_onset"],
    "cmapss_fd003_sensor_degradation": ["accelerating_to_failure", "two_stage_hidden_onset"],
    "phm2014_fuel_cell_voltage": ["battery_rest_recovery", "fuel_cell_reversible_degradation"],
    "femto_bearing_vibration": ["two_stage_hidden_onset"],
}


def make_sources(paths, episode_length, normalize=True, keys=None):
    """The real sources in benchmark order. normalize=False keeps original units and orientation
    (capacity and voltage stay falling quantities)."""
    sources = []
    for key, (cls, _, _, extra) in SOURCES.items():
        if keys is not None and key not in keys:
            continue
        kwargs = dict(extra)
        if not normalize and cls.direction == "decreasing":
            kwargs["direction"] = "increasing"
        sources.append(cls(path=paths[key], episode_length=episode_length, normalize=normalize, **kwargs))
    return sources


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
    missing = [f"{paths[key]} (create it with {SOURCES[key][2]})" for key in SOURCES if not Path(paths[key]).exists()]
    if missing:
        raise FileNotFoundError("Missing processed inputs: " + "; ".join(missing))

    sources = make_sources(paths, episode_length)
    episodes, metadata = load_degradation_sources(sources)
    raw_scale_episodes, _ = load_degradation_sources(make_sources(paths, episode_length, normalize=False))
    for item in metadata:
        item["coverage"] = COVERAGE.get(item["source_name"], "unknown")
        item["motivated_mechanisms"] = MOTIVATED_MECHANISMS.get(item["source_name"], [])
        item["blind"] = not item["motivated_mechanisms"]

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
        "sources": {s.name: {"path": str(s.path), "alignment": s.alignment, "citation": s.citation,
                             "coverage": COVERAGE.get(s.name, "unknown"),
                             "motivated_mechanisms": MOTIVATED_MECHANISMS.get(s.name, []),
                             "blind": not MOTIVATED_MECHANISMS.get(s.name)} for s in sources},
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
