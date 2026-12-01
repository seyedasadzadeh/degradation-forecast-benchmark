# Degradation Forecast Benchmark

A benchmark for **multi-step degradation forecasting**: given the last 80 points of a
degradation curve (battery capacity fade, crack growth, turbofan health, ...), predict the
next 30.

The baseline is a small transformer trained to predict the **next token** of a digitized
time series, then forecasting the horizon by **autoregressive rollout**: it predicts one
step, appends it to the context, and repeats. Rollout errors compound over the horizon, and
reducing that is the goal of the models added on top of this baseline.

## Benchmark setup

All settings are defined in [`src/benchmark.py`](src/benchmark.py):

| setting | value |
|---|---|
| context window | 80 points |
| forecast horizon | 30 points |
| episode length | 120 points (11 evaluation windows per episode) |
| split | 80/20 by episode, seed 42 |
| train | 4,000 synthetic episodes |
| in-distribution test | 1,000 held-out synthetic episodes |
| out-of-distribution test | 204 real episodes (NASA battery, C-MAPSS FD001), never trained on |

Metrics (from [`src/evaluation.py`](src/evaluation.py)) are computed over every sliding
window: MAE, RMSE, bias, final-step MAE/RMSE, slope error, and MAE/MSE at each forecast step.
Every model is scored on exactly the same windows.

### Adding a model

Any object with this method can be benchmarked:

```python
def forecast(self, context: np.ndarray, horizon: int) -> np.ndarray:
    """context: (batch, 80) -> forecast: (batch, horizon), both in the original value scale."""
```

```python
from src.benchmark import compare, load_benchmark_data, summary_table

data = load_benchmark_data()  # {"train", "test", "real"}
results = compare({"rollout": learner, "my model": my_model},
                  {"synthetic test": data["test"], "real": data["real"]})
summary_table(results)
```

The trained `Learner` already implements `forecast` (autoregressive rollout; each step takes the
median of the predicted next-token distribution, see `Learner.predict(decoding=...)`). Two reference forecasters
with no learning are included: `LastValueForecaster` and `LinearTrendForecaster`.

## Baseline results

From `main.ipynb` (1 training epoch, CPU, all windows). Errors are in the benchmark value
scale (0-15); lower is better.

> These numbers predate the generator-v2 corpus and median decoding (argmax rollout on the
> generator-v1 corpus) and are not comparable with newer runs; they will be replaced.

| dataset | model | MAE | RMSE | final-step MAE | bias |
|---|---|---|---|---|---|
| synthetic test (11,000 windows) | last value | 0.787 | 1.281 | 1.652 | -0.772 |
| | linear trend | **0.491** | **1.089** | **0.986** | -0.187 |
| | rollout transformer | 0.698 | 1.197 | 1.483 | -0.635 |
| real (2,244 windows) | last value | 2.254 | 2.917 | 4.616 | -2.252 |
| | linear trend | **1.113** | **2.092** | **1.985** | -0.419 |
| | rollout transformer | 1.792 | 2.587 | 3.737 | -1.784 |

The rollout transformer has the best error for the first few steps, but it falls behind a
straight-line extrapolation after about 4 steps. Its strong negative bias shows why: rollouts
tend to flatten out and under-predict continued degradation.

## Getting started

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements-notebook.txt
python -m ipykernel install --user --name degradation-forecast-benchmark --display-name "Degradation Forecast Benchmark"
jupyter lab
```

Open [`main.ipynb`](main.ipynb) and select the **Degradation Forecast Benchmark** kernel. The
notebook loads the data, trains the baseline (saved to `models/`, not tracked by git),
and produces the comparison table and plots.

Run the tests with `pytest`, or in Docker with `docker build -t dfb-tests . && docker run --rm dfb-tests`.

## Data

The benchmark data is committed, so no download is needed:

| file | contents |
|---|---|
| `degradation_episodes.npy` | 5,000 synthetic episodes x 120 steps (generator v2) |
| `real_degradation_episodes.csv` | 204 real episodes x 120 steps, same 0-15 scale as the synthetic data |
| `real_degradation_episodes_non_normalized.csv` | the same real episodes in original units (plotting only) |
| `artifacts/corpus_metadata.json` | per-episode mechanism and parameters for the synthetic corpus |
| `artifacts/real_corpus_metadata.json` | per-episode source info for the real data |
| `data/processed/*.csv` | standardized NASA battery and C-MAPSS FD001 series the real episodes are built from |

### Synthetic corpus

[`src/generation.py`](src/generation.py) samples from a registry of physically motivated
mechanisms: battery SEI growth, cycle aging, lithium-plating knees and capacity fade;
fatigue crack growth and threshold incubation; creep deformation and rupture; corrosion
pitting and uniform corrosion; abrasive wear, wear transitions and lubrication failure; plus
a generic shape grammar. Each clean trajectory then gets observation effects (autocorrelated
noise, drift, transient spikes, quantization).

**Scope: no random shocks.** Mechanisms whose jumps occur at random times with no warning in
the trajectory itself (`corrosion_passivation_repassivation`, `fatigue_overload_retardation`,
the `shock_relaxation` shape family) are excluded by default. In real equipment such shocks
follow loads or other exogenous variables this benchmark does not contain, so they cannot be
forecast from the context alone. `--include-random-shocks` puts them back.

Rebuild (and upload as a new version of the `degradation-corpus` W&B dataset artifact) with:

```bash
python scripts/build_training_corpus.py --n-synthetic 5000 --episode-length 120 --seed 42 --wandb
```

**Versioning.** `GENERATOR_VERSION` in `src/generation.py` identifies the generator behaviour
(v1: original corpus; v2: no running maximum after noise, random shocks excluded). The build
writes it and the SHA-256 of `degradation_episodes.npy` to `artifacts/corpus_diagnostics.json`.
On W&B every corpus version carries the aliases `generator-v<N>` and `sha-<first 12 hex chars>`;
each training run records the corpus hash and links the matching artifact as its input.

### Real data

The real episodes are built from the processed CSVs in `data/processed/`. Each series is
truncated to the shortest series of its source (132 cycles for NASA, 128 for C-MAPSS) and
then resampled to 120 points:

```bash
python scripts/build_real_episodes.py --episode-length 120
```

To regenerate the processed CSVs from the raw downloads (placed in `data/raw/`, not tracked):

```bash
python scripts/prepare_nasa_battery.py --raw-dir data/raw/nasa_battery --output data/processed/nasa_battery_capacity.csv
python scripts/prepare_cmapss.py --train-path data/raw/cmapss/train_FD001.txt --output data/processed/cmapss_fd001_health.csv --dataset-id FD001
python scripts/prepare_cmapss.py --train-path data/raw/cmapss/train_FD001.txt --output data/processed/cmapss_fd001_sensor_degradation.csv --dataset-id FD001 --signal sensor_degradation
```

`prepare_nasa_battery.py` reads NASA PCoE `.mat` files with `scipy`, or `.csv` files directly.

## Project structure

| path | contents |
|---|---|
| `src/benchmark.py` | benchmark settings, data loading and split, reference forecasters, comparison helpers |
| `src/evaluation.py` | sliding-window forecast metrics for any forecaster |
| `src/model.py` | `DegradationTransformer` (next-token classifier over a digitized series) |
| `src/learner.py` | training loop (`fit`) and autoregressive rollout (`predict` / `forecast`) |
| `src/preprocessing.py` | window normalization, digitizers, context metadata features, datasets |
| `src/losses.py` | distance-weighted cross-entropy |
| `src/callbacks.py` | training progress plot, model saving, optional W&B / MLflow logging |
| `src/generation.py` | synthetic degradation mechanisms and corpus diagnostics |
| `src/ingestion.py`, `src/real_datasets.py` | loading real datasets into the episode format |
| `scripts/` | data preparation and corpus build scripts |
| `main.ipynb` | train and benchmark the rollout baseline |
| `test/` | unit tests |
