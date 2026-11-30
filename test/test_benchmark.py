import numpy as np
import pytest

from src import benchmark
from src.benchmark import LastValueForecaster, LinearTrendForecaster


def test_benchmark_settings_fit_in_an_episode():
    assert benchmark.CONTEXT_WINDOW + benchmark.HORIZON <= benchmark.EPISODE_LENGTH


def test_train_test_split_is_deterministic_and_disjoint():
    episodes = np.arange(50, dtype=np.float32)[:, None] * np.ones((1, 5), dtype=np.float32)
    train_a, test_a = benchmark.train_test_split(episodes, train_fraction=0.8, seed=1)
    train_b, test_b = benchmark.train_test_split(episodes, train_fraction=0.8, seed=1)
    assert np.array_equal(train_a, train_b) and np.array_equal(test_a, test_b)
    assert len(train_a) == 40 and len(test_a) == 10
    assert not set(train_a[:, 0]) & set(test_a[:, 0])


def test_last_value_forecaster_repeats_last_point():
    context = np.array([[1, 2, 3], [5, 4, 4]], dtype=np.float32)
    assert np.array_equal(LastValueForecaster().forecast(context, 3), [[3, 3, 3], [4, 4, 4]])


def test_linear_trend_forecaster_extends_a_line_exactly():
    context = np.array([[0, 2, 4, 6, 8]], dtype=np.float32)
    forecast = LinearTrendForecaster(window=5).forecast(context, 3)
    assert np.allclose(forecast, [[10, 12, 14]])


def test_evaluate_uses_benchmark_window_and_horizon():
    episodes = np.tile(np.arange(benchmark.EPISODE_LENGTH, dtype=np.float32), (3, 1))
    metrics = benchmark.evaluate(LinearTrendForecaster(), episodes)
    windows_per_episode = benchmark.EPISODE_LENGTH - benchmark.CONTEXT_WINDOW - benchmark.HORIZON + 1
    assert metrics["context_window"] == benchmark.CONTEXT_WINDOW
    assert metrics["horizon"] == benchmark.HORIZON
    assert metrics["n_samples"] == 3 * windows_per_episode
    assert metrics["mae"] == pytest.approx(0.0, abs=1e-4)


def test_compare_and_summary_table():
    pd = pytest.importorskip("pandas")
    episodes = np.tile(np.arange(benchmark.EPISODE_LENGTH, dtype=np.float32), (2, 1))
    results = benchmark.compare(
        {"last": LastValueForecaster(), "trend": LinearTrendForecaster()},
        {"toy": episodes},
    )
    table = benchmark.summary_table(results)
    assert isinstance(table, pd.DataFrame)
    assert table.loc[("toy", "trend"), "mae"] < table.loc[("toy", "last"), "mae"]


def test_short_episodes_are_rejected(tmp_path):
    path = tmp_path / "short.npy"
    np.save(path, np.zeros((2, benchmark.CONTEXT_WINDOW + benchmark.HORIZON - 1), dtype=np.float32))
    with pytest.raises(ValueError, match="shorter than"):
        benchmark.load_synthetic_episodes(path)
