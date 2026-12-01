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
| out-of-distribution test | 544 real episodes from 9 sources, scored per source, never trained on |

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
from src.benchmark import compare, load_benchmark_data, real_episodes_by_source, summary_table

data = load_benchmark_data()  # {"train", "test", "real"}
real = real_episodes_by_source(data["real"])  # {"nasa battery": ..., "cmapss fd001": ...}
results = compare({"rollout": learner, "my model": my_model},
                  {"synthetic test": data["test"], **{f"real/{k}": v for k, v in real.items()}})
summary_table(results)
```

The trained `Learner` already implements `forecast` (autoregressive rollout; each step takes the
median of the predicted next-token distribution, see `Learner.predict(decoding=...)`). Two reference forecasters
with no learning are included: `LastValueForecaster` and `LinearTrendForecaster`.

## Patch transformer

[`patch_model.ipynb`](patch_model.ipynb) trains a second model on the same benchmark. Instead of one token per
value, each **8-point patch** of the curve is one token: the id of its nearest shape in a frozen codebook of
1,024 shapes, learned by k-means from the synthetic training split
([`src/patch_tokenizer.py`](src/patch_tokenizer.py), committed as `artifacts/tokenizers/patch8_k1024_gen3.npz`;
`patch8_k1024.npz` is the earlier codebook fitted on the generator-v2 corpus).
The level is removed from the token and given to the model separately, so a shape means the same at any level.

| | rollout transformer | patch transformer |
|---|---|---|
| token | one digitized value | one 8-point shape |
| context | 80 tokens | 10 tokens + their (start, end) levels |
| model | predicts the next value from the last position | GPT-style causal transformer, next-patch target at every position |
| rollout steps for 30 points | 30 | 4 |
| loss | distance-weighted CE over value bins | CE against a soft target shared with similar shapes |
| decoding | median value token | shape with the minimum expected distance ("mbr") |

`python scripts/evaluate_patch_tokenizer.py` checks a codebook before any training: patch reconstruction
error, codebook usage, and the oracle floor (the true future tokens decoded and chained), which is
0.10 MAE on the synthetic test and about 0.2 on the real sources for the committed codebook.

## Baseline results

Run `corpus-v2-baseline`: 1 training epoch, vocab 1000, median decoding, generator-v2 corpus,
real data v2, all windows. Errors are in the benchmark value scale (0-15); lower is better.

> These numbers predate generator v3 and real data v3 (5 new real sources) and will be replaced
> after both models are retrained.

| dataset | windows | model | MAE | final-step MAE | bias |
|---|---|---|---|---|---|
| synthetic test | 11,000 | last value | 0.890 | 1.838 | -0.852 |
| | | linear trend | 0.548 | 1.090 | -0.235 |
| | | rollout transformer | **0.506** | **0.992** | **-0.086** |
| real/nasa battery | 44 | last value | 1.438 | 2.543 | -1.363 |
| | | linear trend | **0.873** | **1.603** | 0.766 |
| | | rollout transformer | 1.087 | 2.124 | 0.885 |
| real/calce battery | 44 | last value | 4.028 | 8.324 | -4.021 |
| | | linear trend | 2.683 | 5.559 | -2.640 |
| | | rollout transformer | **2.445** | **5.096** | **-2.343** |
| real/cmapss fd001 | 1,100 | last value | 3.026 | 6.544 | -3.010 |
| | | linear trend | 1.308 | 2.903 | -1.107 |
| | | rollout transformer | **1.204** | **2.566** | **-0.912** |
| real/cmapss fd003 | 1,100 | last value | 3.025 | 6.467 | -3.012 |
| | | linear trend | 1.287 | 2.740 | -1.105 |
| | | rollout transformer | **1.171** | **2.395** | **-0.841** |

The transformer beats a straight-line extrapolation everywhere except the 4 NASA cells. On the
real data every forecaster under-predicts (negative bias): the windows end in accelerating
degradation (the C-MAPSS run-up to failure, the CALCE capacity knee) that neither a line fit to
the last 20 points nor the rollout fully anticipates. The battery sources have only 44 windows
each, so their differences are indicative only.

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
| `real_degradation_episodes.csv` | 544 real episodes x 120 steps (real data v3), same 0-15 scale as the synthetic data |
| `real_degradation_episodes_non_normalized.csv` | the same real episodes in original units (plotting only) |
| `artifacts/corpus_metadata.json` | per-episode mechanism and parameters for the synthetic corpus |
| `artifacts/real_corpus_metadata.json` | per-episode source info for the real data |
| `artifacts/real_corpus_diagnostics.json` | real data version, per-source counts, SHA-256 |
| `data/processed/*.csv` | per-unit series (battery capacity, turbofan sensors, crack length, fuel-cell voltage, bearing vibration) the real episodes are built from |
| `artifacts/coverage_report.json` | how close each real source is to the synthetic corpus (`scripts/coverage_report.py`) |

### Synthetic corpus

[`src/generation.py`](src/generation.py) samples from a registry of 23 physically motivated
mechanisms (generator v3):

| domain | mechanisms |
|---|---|
| battery | SEI growth (√t), cycle aging, calendar + cycle fade with optional knee, lithium-plating knee, rest recovery with relaxation, multi-stage fade (SEI → active-material loss → one or two plating knees) |
| fatigue | Paris-law crack growth, threshold incubation then growth |
| materials | 3-stage creep, power-law creep to rupture |
| corrosion | uniform corrosion, pitting |
| wear | running-in → steady → severe, abrasive with groove steps, lubrication failure |
| fouling / fuel cell | maintenance sawtooth: reversible build-up removed at periodic cleaning or stops, the remainder accumulating |
| failure | accelerating to failure (inverse-rate law, finite-time blow-up) |
| rotating machinery | hidden onset: flat healthy phase, then exponential growth |
| electronics | early improvement (burn-in), then degradation |
| generic | shape grammar (power, exponential, Gompertz, Weibull, saturation, piecewise, threshold, cyclic, gamma, Wiener, mixtures), crossover between two physical mechanisms, Gaussian-process kernel compositions |

Each clean trajectory then gets observation effects (autocorrelated noise, drift, transient
spikes, quantization). 30% of episodes show only the end of a 1.5–5× longer life, like the real
benchmark windows (`--end-of-life-fraction`).

**Scope: no random shocks.** Mechanisms whose jumps occur at random times with no warning in
the trajectory itself (`corrosion_passivation_repassivation`, `fatigue_overload_retardation`,
the `shock_relaxation` shape family) are excluded by default. In real equipment such shocks
follow loads or other exogenous variables this benchmark does not contain, so they cannot be
forecast from the context alone. `--include-random-shocks` puts them back.

Rebuild (and upload as a new version of the `degradation-corpus` W&B dataset artifact) with:

```bash
python scripts/build_training_corpus.py --n-synthetic 5000 --episode-length 120 --seed 42 --wandb
```

**Pre-training corpus.** A separate 50,000-episode corpus (generator v3, seed 4242) adds training data
only; the benchmark corpus and its synthetic test split stay as they are. It is rebuilt
deterministically rather than committed, and versioned on W&B as `pretraining-corpus`:

```bash
python scripts/build_training_corpus.py --n-synthetic 50000 --seed 4242 --output pretraining_episodes.npy \
    --metadata-output artifacts/pretraining/corpus_metadata.json \
    --diagnostics-output artifacts/pretraining/corpus_diagnostics.json --wandb --artifact-name pretraining-corpus
```

Set `PRETRAINING_CORPUS = Path("pretraining_episodes.npy")` in either notebook to add it to training.

**Versioning.** `GENERATOR_VERSION` in `src/generation.py` identifies the generator behaviour
(v1: original corpus; v2: no running maximum after noise, random shocks excluded; v3: + rest
recovery, multi-stage battery fade, maintenance sawtooth, accelerating to failure, hidden onset,
early improvement, mechanism crossover, kernel compositions, end-of-life crops). The build
writes it and the SHA-256 of `degradation_episodes.npy` to `artifacts/corpus_diagnostics.json`.
On W&B every corpus version carries the aliases `generator-v<N>` and `sha-<first 12 hex chars>`;
each training run records the corpus hash and links the matching artifact as its input.

### Real data

Real episodes are evaluation data only. Each unit becomes one episode:

| source | units | signal | episode | corpus coverage | blind |
|---|---|---|---|---|---|
| `nasa battery` | 4 cells (B0005/6/7/18) | discharge capacity | whole life (132-168 cycles) resampled | covered | no |
| `calce battery` | 4 cells (CS2_35-38) | discharge capacity | whole life (900-1,043 cycles) resampled | covered | no |
| `matr battery` | 124 LFP cells (Severson 2019) | discharge capacity | whole life (150-2,300 cycles) resampled | covered | **yes** |
| `tongji battery` | 117 NCA / NCM cells (Zhu 2022) | discharge capacity | whole life (>= 120 cycles) resampled | covered | **yes** |
| `cmapss fd001` / `fd003` | 100 + 100 engines | sensor composite | last 120 cycles before failure | covered | no |
| `virkler crack` | 68 aluminium specimens | crack length | whole test on a uniform cycle grid | covered | **yes** |
| `fuel cell` | 10 cell voltages, 2 stacks (PHM 2014) | voltage | whole ~1,000 h test resampled | covered | no |
| `femto bearing` | 17 bearings (PRONOSTIA) | vibration RMS | whole run to failure resampled | partly | no |

* **Coverage** says whether the source's phenomenon is represented in the synthetic corpus;
  `scripts/coverage_report.py` measures it as the nearest-neighbour distance of each window to the corpus,
  relative to held-out synthetic windows (FEMTO is the outlier: 3.6x, 27% of windows beyond the synthetic range).
* **Blind** sources motivated no corpus mechanism; the others were looked at while designing generator v3
  (recorded per episode as `motivated_mechanisms`). Notebooks report `real/blind` and `real/seen` separately.
* Units with fewer measurements than the episode length are dropped, never upsampled. Not used: the C-MAPSS
  remaining-useful-life label (a straight line by construction), the other 30 NASA cells (short or broken),
  XJTU-SY bearings (no direct download).

Raw downloads go to `data/raw/` (not tracked); each `scripts/prepare_*.py` docstring gives the source URL:

```bash
python scripts/prepare_nasa_battery.py --input data/raw/nasa_battery/B00{05,06,07,18}.mat
python scripts/prepare_calce_battery.py          # needs openpyxl
python scripts/prepare_matr_battery.py           # needs h5py; ~8 GB of .mat files
python scripts/prepare_tongji_battery.py
python scripts/prepare_cmapss.py --train-path data/raw/cmapss/train_FD001.txt --dataset-id FD001
python scripts/prepare_cmapss.py --train-path data/raw/cmapss/train_FD003.txt --dataset-id FD003
python scripts/prepare_virkler.py                # needs rdata
python scripts/prepare_fuel_cell.py
python scripts/prepare_femto_bearing.py
python scripts/build_real_episodes.py --episode-length 120 --wandb
```

**Versioning.** `REAL_DATA_VERSION` in `scripts/build_real_episodes.py` identifies the build (v1: NASA + C-MAPSS
FD001 remaining-useful-life label + running-max sensor composite; v2: running max and RUL label removed, FD003
and CALCE added; v3: the sources above, with coverage and provenance). `--wandb` uploads a new version of the
`real-episodes` W&B dataset artifact with the aliases `real-v<N>` and `sha-<12 hex>`; training runs record the
real data version and hash and link the matching artifact as an input.

## Project structure

| path | contents |
|---|---|
| `src/benchmark.py` | benchmark settings, data loading and split, reference forecasters, comparison helpers |
| `src/evaluation.py` | sliding-window forecast metrics for any forecaster |
| `src/model.py` | `DegradationTransformer` (next-token classifier over a digitized series) |
| `src/learner.py` | training loop (`fit`) and autoregressive rollout (`predict` / `forecast`) |
| `src/preprocessing.py` | window normalization, digitizers, context metadata features, datasets |
| `src/losses.py` | distance-weighted cross-entropy; shape-aware cross-entropy for patch tokens |
| `src/callbacks.py` | training progress plot, model saving, optional W&B / MLflow logging |
| `src/generation.py` | synthetic degradation mechanisms and corpus diagnostics |
| `src/ingestion.py`, `src/real_datasets.py` | loading real datasets into the episode format |
| `src/corpus_store.py`, `src/model_store.py` | W&B versioning of the datasets; saving and loading trained models |
| `scripts/` | data preparation and corpus build scripts |
| `main.ipynb` | train and benchmark the rollout baseline |
| `src/patch_tokenizer.py`, `src/patch_model.py`, `src/patch_learner.py` | patch tokenizer (codebook of shapes), patch transformer, its training data and rollout |
| `patch_model.ipynb` | train and benchmark the patch transformer |
| `test/` | unit tests |
