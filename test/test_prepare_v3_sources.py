import importlib.util
import json
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_virkler_regrid_is_uniform_in_cycles():
    virkler = _load("prepare_virkler")
    lengths = np.array([9.0, 10.0, 20.0, 50.0])
    cycles = np.array([0.0, 100.0, 150.0, 160.0])  # crack accelerates: fixed lengths at shrinking intervals
    grid, crack = virkler.regrid(lengths, cycles, n_points=5)
    assert np.allclose(np.diff(grid), 40.0)
    assert crack[0] == 9.0 and crack[-1] == 50.0
    assert np.all(np.diff(crack, 2) >= -1e-9)  # convex in time, as crack growth should be


def test_femto_block_means():
    femto = _load("prepare_femto_bearing")
    assert np.allclose(femto.block_means(np.arange(10.0), 5), [0.5, 2.5, 4.5, 6.5, 8.5])
    assert len(femto.block_means(np.arange(7.0), 20)) == 7  # fewer snapshots than blocks: one block each


def test_femto_snapshot_rms_handles_both_delimiters(tmp_path):
    femto = _load("prepare_femto_bearing")
    for delimiter in (",", ";"):
        path = tmp_path / f"acc_{ord(delimiter)}.csv"
        path.write_text("\n".join(delimiter.join(["9", "39", "39", "6.5e+05", str(v), "0.1"]) for v in (3.0, -4.0)))
        assert np.isclose(femto.snapshot_rms(path), np.sqrt(12.5))


def test_matr_and_tongji_cleaning_drop_glitches():
    matr = _load("prepare_matr_battery")
    capacity = np.linspace(1.07, 0.88, 60)
    capacity[[5, 30]] = [0.0, 0.90]  # instrument glitch and an interrupted cycle
    cycles, cleaned = matr.clean_capacity(capacity)
    assert 5 not in cycles and 30 not in cycles and len(cleaned) == 58

    tongji = _load("prepare_tongji_battery")
    cycles = np.arange(1, 61)
    capacity = np.linspace(3.3, 2.6, 60)
    capacity[[0, 20]] = [0.4, 2.0]  # incomplete first cycle, interrupted cycle
    kept, _ = tongji.clean(cycles, capacity)
    assert 1 not in kept and 21 not in kept


def test_real_metadata_records_coverage_and_provenance():
    metadata = json.loads(Path("artifacts/real_corpus_metadata.json").read_text())
    assert {"coverage", "blind", "motivated_mechanisms"} <= set(metadata[0])
    blind = {m["source_name"] for m in metadata if m["blind"]}
    assert blind == {"matr_lfp_battery_capacity", "tongji_battery_capacity", "virkler_crack_growth"}


def test_coverage_nearest_distance():
    coverage = _load("coverage_report")
    reference = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    queries = np.array([[0.1, 0.1], [0.9, 1.1]], dtype=np.float32)
    assert np.allclose(coverage.nearest_distance(queries, reference), [0.1, 0.1])
