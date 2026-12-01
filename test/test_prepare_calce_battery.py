import importlib.util
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prepare_calce_battery.py"
spec = importlib.util.spec_from_file_location("prepare_calce_battery", SCRIPT_PATH)
prepare_calce_battery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_calce_battery)


def test_remove_outliers_drops_partial_discharges_only():
    capacity = np.linspace(1.1, 0.8, 40)
    capacity[[7, 25]] = [0.6, 0.82]  # a partial cycle and a cycle split across two files
    keep = prepare_calce_battery.remove_outliers(capacity, window=15, threshold=0.04)
    assert not keep[7] and not keep[25]
    assert keep.sum() == 38


def test_remove_outliers_keeps_a_steep_knee():
    cycles = np.arange(200)
    capacity = np.where(cycles < 150, 1.1 - 0.001 * cycles, 0.95 - 0.01 * (cycles - 150))
    assert prepare_calce_battery.remove_outliers(capacity).all()
