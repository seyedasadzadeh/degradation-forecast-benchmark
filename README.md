# Degradation Forecast Benchmark: point tokens and chunk tokens

Given the last 80 points of a degradation curve, predict the next 30.

**Baseline (this repo, [`main.ipynb`](main.ipynb)).** A small transformer reads the curve one token per
point (each value scaled within its window and put into one of 1,000 bins) and learns to predict the
next point. It forecasts 30 points by **autoregressive rollout**: predict one point, append it to the
input, repeat. From the second step on it builds on its own guesses, so errors pile up over the horizon.

**Chunk tokens ([`chunk.ipynb`](chunk.ipynb)).** Instead of one token per point, each short chunk of
the curve becomes one token, chosen from a library of typical shapes learned from the training curves
with k-means ([`src/chunking.py`](src/chunking.py)). A 30-point forecast then takes a few rollout steps
instead of 30. The notebook builds libraries for several chunk sizes, scores each on validation episodes
against a fixed design bar (rebuild accuracy, decreasing and zigzag shapes, token coverage), chooses one
chunk size and exports its library to `models/`. No model is trained on chunk tokens in this repo.

**Next step (not in this repo).** Train a transformer on the chosen chunk tokens and compare its rollout
forecast with the baseline on the same held-out test windows.

## Setup

| setting | value |
|---|---|
| context window | 80 points |
| forecast horizon | 30 points |
| episode length | 120 points (11 evaluation windows per episode) |
| data | 4,835 synthetic degradation episodes, [`degradation_episodes.npy`](degradation_episodes.npy) |
| split | 80/20 by episode, seed 42: 3,868 train, 967 held-out test |
| chunk design | validation = first 15% of the training episodes (580); libraries fitted on the other 3,288 |

All settings are in [`src/benchmark.py`](src/benchmark.py). Metrics ([`src/evaluation.py`](src/evaluation.py))
are computed over every sliding window of the test episodes: MAE, RMSE, bias, final-step MAE/RMSE,
slope error, and MAE at each forecast step. Errors are in the benchmark value scale (0-15); lower is better.

Any model with this method can be scored with `compare(...)`:

```python
def forecast(self, context: np.ndarray, horizon: int) -> np.ndarray:
    """context: (batch, 80) -> forecast: (batch, horizon), both in the original value scale."""
```

## Getting started

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

In the first settings cell of `main.ipynb`:

* `QUICK_RUN = True` trains on 200 episodes for 3 epochs (about 10 minutes on CPU) to check the pipeline.
* `QUICK_RUN = False` is the full run: 1 epoch on 3,868 episodes, about 1 hour on CPU.
* `TRAIN = False` loads a saved model from `models/` instead of training.

## Files

| path | contents |
|---|---|
| `degradation_episodes.npy` | synthetic episodes, shape (4835, 120) |
| `removed_oscillating_episodes.npy` | 165 oscillating episodes taken out of the synthetic data, kept for reference |
| `src/benchmark.py` | settings, train/test split, reference forecasters, `compare`, result table and plots |
| `src/evaluation.py` | sliding-window forecast metrics for any forecaster |
| `src/preprocessing.py` | window scaling, value digitizers, training dataset (variable-length contexts) |
| `src/model.py` | `DegradationTransformer` |
| `src/losses.py` | distance-weighted cross-entropy |
| `src/learner.py` | training loop (`fit`, with periodic test loss) and autoregressive rollout (`predict` / `forecast`) |
| `src/callbacks.py` | live train/test loss plot, model saving |
| `src/model_store.py` | load a saved model with its digitizer |
| `src/chunking.py` | cut curves into chunks, fit a chunk library (k-means), encode curves to tokens and decode them back |
| `main.ipynb` | train and benchmark the baseline |
| `chunk.ipynb` | build chunk libraries, check them against the design bar, choose and export one |
