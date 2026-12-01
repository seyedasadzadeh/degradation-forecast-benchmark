"""
Real-world degradation sources used as the out-of-distribution benchmark test set.

Each source reads a processed CSV (one row per unit and cycle, see scripts/prepare_*.py)
and turns every unit into one episode:

* batteries (NASA, CALCE): the whole capacity-fade life of a cell, resampled to the
  episode length (alignment="resample_each");
* turbofans (C-MAPSS): the last `episode_length` cycles before failure at the original
  one-point-per-cycle step (alignment="last"); the healthy early life is mostly flat noise.
"""
from dataclasses import dataclass
from pathlib import Path

from .ingestion import CSVDatasetSource


@dataclass(frozen=True)
class _CitedCSVSource(CSVDatasetSource):
    dataset_url: str = ""
    citation: str = ""
    monotonic_expected: bool = True

    def load(self):
        episodes, metadata = super().load()
        for item in metadata:
            item["dataset_url"] = self.dataset_url
            item["citation"] = self.citation
            item["alignment"] = self.alignment
            item["monotonic_expected"] = self.monotonic_expected
            item["raw_schema"] = {
                "id_column": self.id_column,
                "time_column": self.time_column,
                "value_column": self.value_column,
            }
        return episodes, metadata


@dataclass(frozen=True)
class NASABatteryCapacitySource(_CitedCSVSource):
    path: str | Path = ""
    name: str = "nasa_battery_capacity"
    domain: str = "battery"
    observed_variable: str = "capacity"
    mechanism_family: str = "capacity_fade_lab_cycles"
    parent_mechanism: str | None = "battery_capacity_fade"
    source_type: str = "real"
    direction: str = "decreasing"
    value_column: str | None = "capacity"
    id_column: str | None = "cell_id"
    time_column: str | None = "cycle"
    episode_length: int | None = 100
    alignment: str = "resample_each"
    dataset_url: str = "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/"
    citation: str = "NASA Ames Prognostics Center of Excellence Battery Data Set"


@dataclass(frozen=True)
class CALCEBatteryCapacitySource(_CitedCSVSource):
    path: str | Path = ""
    name: str = "calce_cs2_battery_capacity"
    domain: str = "battery"
    observed_variable: str = "capacity"
    mechanism_family: str = "capacity_fade_lab_cycles"
    parent_mechanism: str | None = "battery_capacity_fade"
    source_type: str = "real"
    direction: str = "decreasing"
    value_column: str | None = "capacity"
    id_column: str | None = "cell_id"
    time_column: str | None = "cycle"
    episode_length: int | None = 100
    alignment: str = "resample_each"
    dataset_url: str = "https://calce.umd.edu/battery-data"
    citation: str = "CALCE Battery Research Group, University of Maryland: CS2 cells"


@dataclass(frozen=True)
class CMAPSSTurbofanSensorSource(_CitedCSVSource):
    path: str | Path = ""
    name: str = "cmapss_fd001_sensor_degradation"
    domain: str = "turbofan"
    observed_variable: str = "sensor_degradation"
    mechanism_family: str = "sensor_composite_turbofan_degradation"
    parent_mechanism: str | None = "turbofan_degradation"
    source_type: str = "real_simulated"
    direction: str = "increasing"
    value_column: str | None = "sensor_degradation"
    id_column: str | None = "engine_id"
    time_column: str | None = "cycle"
    episode_length: int | None = 100
    alignment: str = "last"
    monotonic_expected: bool = False
    dataset_url: str = "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"
    citation: str = "NASA C-MAPSS Jet Engine Simulated Data"
