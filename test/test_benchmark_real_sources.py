import json

import numpy as np

from src.benchmark import real_episodes_by_source


def test_real_episodes_by_source_splits_in_benchmark_order(tmp_path):
    names = ["cmapss_fd001_sensor_degradation", "nasa_battery_capacity", "cmapss_fd001_sensor_degradation"]
    metadata_path = tmp_path / "meta.json"
    metadata_path.write_text(json.dumps([{"source_name": n} for n in names]))
    episodes = np.arange(3)[:, None] * np.ones((3, 4))

    by_source = real_episodes_by_source(episodes, metadata_path)

    assert list(by_source) == ["nasa battery", "cmapss fd001"]
    assert by_source["nasa battery"][:, 0].tolist() == [1]
    assert by_source["cmapss fd001"][:, 0].tolist() == [0, 2]


def test_committed_real_data_matches_its_metadata():
    from src.benchmark import load_real_episodes

    by_source = real_episodes_by_source(load_real_episodes())
    assert {name: len(e) for name, e in by_source.items()} == {
        "nasa battery": 4, "calce battery": 4, "cmapss fd001": 100, "cmapss fd003": 100}
    for episodes in by_source.values():
        assert (np.abs(np.diff(episodes, axis=1)) < 1e-6).mean() < 0.01  # no plateaus/staircases
