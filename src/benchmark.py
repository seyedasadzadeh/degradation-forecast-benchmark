"""
Shared benchmark setup: the fixed data split, the forecaster interface, and
scoring helpers. Every model compared in this repo (autoregressive rollout,
one-shot, RL fine-tuned, ...) is evaluated through this module so the numbers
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
PRETRAINING_EPISODES_PATH = Path("pretraining_episodes.npy")  # optional extra training data, see load_pretraining_episodes
REAL_EPISODES_PATH = Path("real_degradation_episodes.csv")
REAL_EPISODES_RAW_SCALE_PATH = Path("real_degradation_episodes_non_normalized.csv")
REAL_METADATA_PATH = Path("artifacts/real_corpus_metadata.json")
REAL_DIAGNOSTICS_PATH = Path("artifacts/real_corpus_diagnostics.json")

# Short display names of the real sources, in benchmark order
REAL_SOURCE_NAMES = {
    "nasa_battery_capacity": "nasa battery",
    "calce_cs2_battery_capacity": "calce battery",
    "matr_lfp_battery_capacity": "matr battery",
    "tongji_battery_capacity": "tongji battery",
    "cmapss_fd001_sensor_degradation": "cmapss fd001",
    "cmapss_fd003_sensor_degradation": "cmapss fd003",
    "virkler_crack_growth": "virkler crack",
    "phm2014_fuel_cell_voltage": "fuel cell",
    "femto_bearing_vibration": "femto bearing",
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _check_episodes(episodes, name):
    if episodes.ndim != 2:
        raise ValueError(f"{name}: expected a 2D (n_episodes, episode_length) array, got {episodes.shape}.")
    if episodes.shape[1] < CONTEXT_WINDOW + HORIZON:
        raise ValueError(
            f"{name}: episode length {episodes.shape[1]} is shorter than "
            f"CONTEXT_WINDOW + HORIZON = {CONTEXT_WINDOW + HORIZON}. Rebuild the data "
            f"with --episode-length {EPISODE_LENGTH} (see README)."
        )
    return episodes


def load_synthetic_episodes(path=SYNTHETIC_EPISODES_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build it with scripts/build_training_corpus.py.")
    return _check_episodes(np.load(path).astype(np.float32), str(path))


def load_real_episodes(path=REAL_EPISODES_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build it with scripts/build_real_episodes.py.")
    return _check_episodes(np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32), str(path))


def load_pretraining_episodes(path=PRETRAINING_EPISODES_PATH):
    """The large synthetic pre-training corpus: extra *training* episodes only (built with a
    different seed than the benchmark corpus, so the synthetic test split is untouched)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with: python scripts/build_training_corpus.py --n-synthetic 50000 "
            f"--seed 4242 --output {path} --metadata-output artifacts/pretraining/corpus_metadata.json "
            "--diagnostics-output artifacts/pretraining/corpus_diagnostics.json")
    return _check_episodes(np.load(path).astype(np.float32), str(path))


def real_episodes_by_source(episodes, metadata_path=REAL_METADATA_PATH):
    """Split the real episodes into {display name: episodes}, one entry per source.

    Score every source separately: the sources differ in size (4 to 100 units) and
    difficulty, so a single pooled number is dominated by the largest source.
    """
    import json

    metadata = json.loads(Path(metadata_path).read_text())
    if len(metadata) != len(episodes):
        raise ValueError(f"{metadata_path} describes {len(metadata)} episodes, got {len(episodes)}. "
                         "Rebuild both with scripts/build_real_episodes.py.")
    sources = np.array([item["source_name"] for item in metadata])
    names = list(dict.fromkeys(sources))
    names.sort(key=lambda name: list(REAL_SOURCE_NAMES).index(name) if name in REAL_SOURCE_NAMES else len(REAL_SOURCE_NAMES))
    return {REAL_SOURCE_NAMES.get(name, name): episodes[sources == name] for name in names}


def real_episodes_by_provenance(episodes, metadata_path=REAL_METADATA_PATH):
    """Split the real episodes into {"blind": ..., "seen": ...}.

    "seen" sources motivated at least one synthetic-corpus mechanism (we looked at them while
    designing the corpus); "blind" sources did not, so they are the fairer out-of-distribution
    test. Recorded per episode by scripts/build_real_episodes.py.
    """
    import json

    metadata = json.loads(Path(metadata_path).read_text())
    blind = np.array([bool(item.get("blind", False)) for item in metadata])
    return {"blind": episodes[blind], "seen": episodes[~blind]}


def train_test_split(episodes, train_fraction=TRAIN_FRACTION, seed=SEED):
    """Deterministic episode-level split (no window from a test episode is ever trained on)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(episodes))
    n_train = int(train_fraction * len(episodes))
    return episodes[order[:n_train]], episodes[order[n_train:]]


def load_benchmark_data():
    """
    Returns a dict with:
        train: synthetic training episodes (the only data any model is fit on)
        test:  held-out synthetic episodes (in-distribution evaluation)
        real:  NASA + CALCE battery and C-MAPSS FD001/FD003 episodes (out-of-distribution
               evaluation, never trained on); split them by source with real_episodes_by_source
    """
    train, test = train_test_split(load_synthetic_episodes())
    return {"train": train, "test": test, "real": load_real_episodes()}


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
