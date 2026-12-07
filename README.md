# Degradation Forecast Benchmark: point tokens vs. patch tokens

Given the last 80 points of a degradation curve, predict the next 30.

**Baseline (this repo, [`main.ipynb`](main.ipynb)).** A small transformer reads the curve one token per
point (each value scaled within its window and put into one of 1,000 bins) and learns to predict the
next point. It forecasts 30 points by **autoregressive rollout**: predict one point, append it to the
input, repeat. From the second step on it builds on its own guesses, so errors pile up over the horizon.

**Next step.** Replace one-token-per-point with **patch tokens**: each short chunk of the curve becomes
one token, chosen from a library of typical shapes learned from the training curves. A 30-point forecast
then takes a few rollout steps instead of 30. The patch model is trained on the same data and scored on
the same held-out windows as the baseline.

## Setup

| setting | value |
|---|---|
| context window | 80 points |
| forecast horizon | 30 points |
| episode length | 120 points (11 evaluation windows per episode) |
| data | 5,000 synthetic degradation episodes, [`degradation_episodes.npy`](degradation_episodes.npy) |
| split | 80/20 by episode, seed 42: 4,000 train, 1,000 held-out test |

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
jupyter lab main.ipynb
```

In the notebook's first settings cell:

* `QUICK_RUN = True` trains on 200 episodes for 3 epochs (about 10 minutes on CPU) to check the pipeline.
* `QUICK_RUN = False` is the full run: 1 epoch on 4,000 episodes, about 1 hour on CPU.
* `TRAIN = False` loads a saved model from `models/` instead of training.

## Files

| path | contents |
|---|---|
| `degradation_episodes.npy` | synthetic episodes, shape (5000, 120) |
| `src/benchmark.py` | settings, train/test split, reference forecasters, `compare`, result table and plots |
| `src/evaluation.py` | sliding-window forecast metrics for any forecaster |
| `src/preprocessing.py` | window scaling, value digitizers, training dataset (variable-length contexts) |
| `src/model.py` | `DegradationTransformer` |
| `src/losses.py` | distance-weighted cross-entropy |
| `src/learner.py` | training loop (`fit`, with periodic test loss) and autoregressive rollout (`predict` / `forecast`) |
| `src/callbacks.py` | live train/test loss plot, model saving |
| `src/model_store.py` | load a saved model with its digitizer |
| `main.ipynb` | train and benchmark the baseline |
