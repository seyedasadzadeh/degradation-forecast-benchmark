import importlib.util
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_cmapss.py"
spec = importlib.util.spec_from_file_location("prepare_cmapss", SCRIPT_PATH)
prepare_cmapss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_cmapss)


def _write_train_file(path, sensor_columns_by_engine):
    """sensor_columns_by_engine: {engine_id: [(sensor_2, sensor_3), ...] per cycle}."""
    rows = []
    for engine_id, cycles in sensor_columns_by_engine.items():
        for cycle, (sensor_2, sensor_3) in enumerate(cycles, start=1):
            values = [engine_id, cycle, 0.0, 0.0, 0.0, 1.0, sensor_2, sensor_3] + [1.0] * 18
            rows.append(" ".join(str(value) for value in values))
    path.write_text("\n".join(rows), encoding="utf-8")


def test_prepare_cmapss_rejects_invalid_file(tmp_path):
    train_path = tmp_path / "bad.txt"
    train_path.write_text("1\n2\n3\n", encoding="utf-8")
    try:
        prepare_cmapss.prepare_cmapss_sensor_degradation(train_path=train_path, output_path=tmp_path / "out.csv")
    except ValueError as e:
        assert "at least unit and cycle columns" in str(e)
    else:
        raise AssertionError("Expected a ValueError for invalid C-MAPSS data.")


def test_sensor_degradation_keeps_dips_no_running_max(tmp_path):
    train_path = tmp_path / "train_FD001.txt"
    # sensor 2 rises with a dip at cycle 4; sensor 3 constant (ignored, zero span)
    _write_train_file(train_path, {1: [(100, 5), (101, 5), (103, 5), (101.5, 5), (104, 5), (106, 5)]})
    _, rows = prepare_cmapss.prepare_cmapss_sensor_degradation(
        train_path=train_path, output_path=tmp_path / "out.csv", sensor_numbers=(2, 3), smooth_window=1)
    values = [row["sensor_degradation"] for row in rows]
    assert values[3] < values[2]  # the dip survives: no running maximum
    assert values[0] == 0.0 and values[-1] == 1.0


def test_sensor_orientation_is_per_engine(tmp_path):
    # Engine 1 degrades with sensor 2 rising, engine 2 with sensor 2 falling (as with
    # FD003's two fault modes). Both composites must rise.
    train_path = tmp_path / "train_FD003.txt"
    _write_train_file(train_path, {
        1: [(100 + c, 5) for c in range(6)],
        2: [(100 - c, 5) for c in range(6)],
    })
    _, rows = prepare_cmapss.prepare_cmapss_sensor_degradation(
        train_path=train_path, output_path=tmp_path / "out.csv", dataset_id="FD003",
        sensor_numbers=(2, 3), smooth_window=1)
    for engine_id in (1, 2):
        values = [row["sensor_degradation"] for row in rows if row["engine_id"] == engine_id]
        assert values == sorted(values) and values[-1] > values[0]


def test_default_output_path_follows_dataset_id():
    assert prepare_cmapss.default_output("FD003").name == "cmapss_fd003_sensor_degradation.csv"


def test_prepare_cmapss_sensor_degradation_from_train_file(tmp_path):
    train_path = tmp_path / "train_FD001.txt"
    rows = []
    for engine_id in [1, 2]:
        for cycle in [1, 2, 3, 4]:
            sensor_2 = 100 + cycle * engine_id
            sensor_3 = 90 - cycle * engine_id
            values = [engine_id, cycle, 0.0, 0.0, 0.0]
            sensors = [sensor_2, sensor_3] + [1.0] * 19
            rows.append(" ".join(str(value) for value in values + sensors))
    train_path.write_text("\n".join(rows), encoding="utf-8")

    output = tmp_path / "cmapss_fd001_sensor_degradation.csv"

    output_path, extracted = prepare_cmapss.prepare_cmapss_sensor_degradation(
        train_path=train_path,
        output_path=output,
        sensor_numbers=(2, 3),
        smooth_window=1,
    )

    assert output_path == output
    assert len(extracted) == 8
    assert output.read_text(encoding="utf-8").splitlines()[0] == "engine_id,cycle,sensor_degradation"
    first_engine = [row for row in extracted if row["engine_id"] == 1]
    assert first_engine[0]["sensor_degradation"] < first_engine[-1]["sensor_degradation"]
