import numpy as np

from src.real_datasets import CALCEBatteryCapacitySource
from src.real_datasets import CMAPSSTurbofanSensorSource
from src.real_datasets import NASABatteryCapacitySource


def test_nasa_battery_capacity_source_loads_processed_local_csv(tmp_path):
    path = tmp_path / "nasa_battery_capacity.csv"
    path.write_text(
        "cell_id,cycle,capacity\n"
        "B0005,0,1.86\n"
        "B0006,0,1.88\n"
        "B0005,1,1.82\n"
        "B0006,1,1.83\n"
        "B0005,2,1.74\n"
        "B0006,2,1.72\n",
        encoding="utf-8",
    )

    source = NASABatteryCapacitySource(path=path, episode_length=5, alignment="truncate")
    episodes, metadata = source.load()

    assert episodes.shape == (2, 5)
    assert episodes.dtype == np.float32
    assert np.allclose(episodes[:, 0], 0)
    assert np.all(episodes[:, -1] > episodes[:, 1])
    assert {item["episode_id"] for item in metadata} == {"B0005", "B0006"}
    assert {item["domain"] for item in metadata} == {"battery"}
    assert {item["source_name"] for item in metadata} == {"nasa_battery_capacity"}
    assert all(item["parent_mechanism"] == "battery_capacity_fade" for item in metadata)
    assert all(item["raw_schema"]["value_column"] == "capacity" for item in metadata)
    assert all("NASA Ames" in item["citation"] for item in metadata)


def test_nasa_battery_capacity_source_supports_custom_processed_schema(tmp_path):
    path = tmp_path / "custom_nasa.csv"
    path.write_text(
        "battery,cycle_index,cap_ah\n"
        "cell_a,0,2.0\n"
        "cell_a,1,1.8\n"
        "cell_a,2,1.4\n",
        encoding="utf-8",
    )

    source = NASABatteryCapacitySource(
        path=path,
        episode_length=3,
        id_column="battery",
        time_column="cycle_index",
        value_column="cap_ah",
    )
    episodes, metadata = source.load()

    assert episodes.shape == (1, 3)
    assert metadata[0]["episode_id"] == "cell_a"
    assert metadata[0]["raw_schema"] == {
        "id_column": "battery",
        "time_column": "cycle_index",
        "value_column": "cap_ah",
    }


def test_cmapss_turbofan_sensor_source_loads_processed_local_csv(tmp_path):
    path = tmp_path / "cmapss_fd001_sensor_degradation.csv"
    path.write_text(
        "engine_id,cycle,sensor_degradation\n"
        "1,1,0.1\n"
        "1,2,0.4\n"
        "1,3,0.8\n"
        "2,1,0.2\n"
        "2,2,0.7\n",
        encoding="utf-8",
    )

    source = CMAPSSTurbofanSensorSource(path=path, episode_length=4, alignment="truncate")
    episodes, metadata = source.load()

    assert episodes.shape == (2, 4)
    assert np.allclose(episodes[:, 0], 0)
    assert np.all(episodes[:, -1] > episodes[:, 1])
    assert {item["observed_variable"] for item in metadata} == {"sensor_degradation"}
    assert {item["mechanism"] for item in metadata} == {"cmapss_fd001_sensor_degradation"}
    assert all(item["monotonic_expected"] is False for item in metadata)


def test_cmapss_source_keeps_last_cycles_before_failure(tmp_path):
    path = tmp_path / "cmapss_fd003_sensor_degradation.csv"
    lines = ["engine_id,cycle,sensor_degradation"]
    lines += [f"1,{c},{c / 10}" for c in range(1, 11)]       # 10 cycles
    lines += [f"2,{c},{(c / 6) ** 2}" for c in range(1, 7)]  # 6 cycles
    lines += [f"3,{c},{c}" for c in range(1, 4)]             # 3 cycles: too short, dropped
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    source = CMAPSSTurbofanSensorSource(path=path, episode_length=5, name="cmapss_fd003_sensor_degradation",
                                        normalize=False)
    episodes, metadata = source.load()

    assert episodes.shape == (2, 5)
    assert np.allclose(episodes[0], [0.6, 0.7, 0.8, 0.9, 1.0])  # last 5 cycles, original step
    assert [item["episode_id"] for item in metadata] == ["1", "2"]
    assert {item["source_name"] for item in metadata} == {"cmapss_fd003_sensor_degradation"}
    assert {item["alignment"] for item in metadata} == {"last"}


def test_battery_sources_resample_each_whole_life(tmp_path):
    path = tmp_path / "calce.csv"
    lines = ["cell_id,cycle,capacity"]
    lines += [f"CS2_35,{c},{1.1 - c * 0.01}" for c in range(9)]   # 9 cycles
    lines += [f"CS2_36,{c},{1.1 - c * 0.02}" for c in range(5)]   # 5 cycles
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    episodes, metadata = CALCEBatteryCapacitySource(path=path, episode_length=5).load()

    assert episodes.shape == (2, 5)
    # both cells span their whole life: start at 0 and end at the maximum of the scale
    assert np.allclose(episodes[:, 0], 0) and np.allclose(episodes[:, -1], episodes.max())
    assert [item["episode_id"] for item in metadata] == ["CS2_35", "CS2_36"]
    assert all("CALCE" in item["citation"] for item in metadata)
