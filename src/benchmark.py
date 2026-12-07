"""
Shared benchmark setup: the fixed data split, the forecaster interface, and
scoring helpers. Every model compared in this repo (autoregressive rollout,
patch tokens, ...) is evaluated through this module so the numbers
are directly comparable.

Forecaster interface
--------------------
Any object with a `forecast(context, horizon)` method:

    context: np.ndarray, shape (batch, CONTEXT_WINDOW), original value scale
    returns: np.ndarray, shape (batch, horizon), original value scale
"""
from pathlib import Path

import numpy as np

from .evaluation import forecast_metrics

# ---------------------------------------------------------------------------
# Benchmark settings: change these only deliberately, all results depend on them
# ---------------------------------------------------------------------------
CONTEXT_WINDOW = 80
HORIZON = 30
EPISODE_LENGTH = 120  # >= CONTEXT_WINDOW + HORIZON; 11 evaluation windows per episode
SEED = 42
TRAIN_FRACTION = 0.8

SYNTHETIC_EPISODES_PATH = Path("degradation_episodes.npy")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _check_episodes(episodes, name):
    if episodes.ndim != 2:
        raise ValueError(f"{name}: expected a 2D (n_episodes, episode_length) array, got {episodes.shape}.")
    if episodes.shape[1] < CONTEXT_WINDOW + HORIZON:
        raise ValueError(
            f"{name}: episode length {episodes.shape[1]} is shorter than "
            f"CONTEXT_WINDOW + HORIZON = {CONTEXT_WINDOW + HORIZON}."
        )
    return episodes


def load_synthetic_episodes(path=SYNTHETIC_EPISODES_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    return _check_episodes(np.load(path).astype(np.float32), str(path))


def train_test_split(episodes, train_fraction=TRAIN_FRACTION, seed=SEED):
    """Deterministic episode-level split (no window from a test episode is ever trained on)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(episodes))
    n_train = int(train_fraction * len(episodes))
    return episodes[order[:n_train]], episodes[order[n_train:]]


def is_oscillating(episodes, rhythm=0.2, fall=0.15):
    """
    True for episodes dominated by regular up-and-down swings rather than degradation:
    a strong regular rhythm (share of step-to-step variation in one frequency of at least
    4 cycles per episode) AND a big fall back (largest drop from a peak, relative to range).
    """
    episodes = np.asarray(episodes, dtype=np.float64)
    steps = np.diff(episodes, axis=1)
    power = np.abs(np.fft.rfft(steps - steps.mean(1, keepdims=True), axis=1)) ** 2
    rhythm_share = power[:, 4:].max(1) / power[:, 1:].sum(1)
    fall_back = (np.maximum.accumulate(episodes, 1) - episodes).max(1) / np.ptp(episodes, 1)
    return (rhythm_share > rhythm) & (fall_back > fall)


def load_benchmark_data():
    """
    Returns a dict with:
        train: synthetic training episodes (the only data any model is fit on)
        test:  held-out synthetic episodes, never trained on
    """
    train, test = train_test_split(load_synthetic_episodes())
    return {"train": train, "test": test}


# ---------------------------------------------------------------------------
# Reference forecasters (no learning) - every model should beat these
# ---------------------------------------------------------------------------
class LastValueForecaster:
    """Persistence: repeat the last observed value."""

    def forecast(self, context, horizon):
        context = np.atleast_2d(context)
        return np.repeat(context[:, -1:], horizon, axis=1)


class LinearTrendForecaster:
    """Fit a straight line to the last `window` points and extend it."""

    def __init__(self, window=20):
        self.window = int(window)

    def forecast(self, context, horizon):
        context = np.atleast_2d(np.asarray(context, dtype=np.float64))
        y = context[:, -self.window:]
        t = np.arange(y.shape[1], dtype=np.float64)
        t_centered = t - t.mean()
        slope = (y - y.mean(axis=1, keepdims=True)) @ t_centered / (t_centered @ t_centered)
        last_fit = y.mean(axis=1) + slope * t_centered[-1]
        steps = np.arange(1, horizon + 1, dtype=np.float64)
        return (last_fit[:, None] + slope[:, None] * steps[None, :]).astype(np.float32)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def evaluate(forecaster, episodes, max_samples=None, return_predictions=False, **kwargs):
    """Score one forecaster with the benchmark context window and horizon."""
    return forecast_metrics(
        forecaster,
        episodes,
        horizon=HORIZON,
        context_window=CONTEXT_WINDOW,
        max_samples=max_samples,
        seed=SEED,
        return_predictions=return_predictions,
        **kwargs,
    )


def compare(forecasters, datasets, max_samples=None):
    """
    Evaluate every forecaster on every dataset.

    forecasters: {name: forecaster}
    datasets:    {name: episodes array}
    Returns {dataset_name: {forecaster_name: metrics}}.
    """
    return {
        data_name: {
            model_name: evaluate(forecaster, episodes, max_samples=max_samples)
            for model_name, forecaster in forecasters.items()
        }
        for data_name, episodes in datasets.items()
    }


SUMMARY_METRICS = ("mae", "rmse", "final_mae", "bias", "slope_mae")


def summary_table(results, metrics=SUMMARY_METRICS):
    """Flatten `compare` output into a pandas DataFrame (dataset x model rows)."""
    import pandas as pd

    rows = []
    for data_name, by_model in results.items():
        for model_name, m in by_model.items():
            rows.append({"dataset": data_name, "model": model_name, "n_windows": m["n_samples"],
                         **{k: m[k] for k in metrics}})
    return pd.DataFrame(rows).set_index(["dataset", "model"])


def plot_error_by_horizon(results, metric="per_horizon_mae", axes=None):
    """One panel per dataset: error at each forecast step, one line per model."""
    import matplotlib.pyplot as plt

    if axes is None:
        ncols = min(3, len(results))
        nrows = -(-len(results) // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False)
        for ax in axes.ravel()[len(results):]:
            fig.delaxes(ax)
        axes = axes.ravel()
    for ax, (data_name, by_model) in zip(axes, results.items()):
        for model_name, m in by_model.items():
            ax.plot(np.arange(1, len(m[metric]) + 1), m[metric], label=model_name)
        ax.set_title(f"{data_name}: {metric.replace('per_horizon_', '').upper()} by forecast step")
        ax.set_xlabel("Steps ahead")
        ax.set_ylabel(metric.replace("per_horizon_", "").upper())
        ax.legend()
    return axes
