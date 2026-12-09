# Task A narration guide: chunk design and chunk transformer

**Changes to your idea form:**
- Change "100-value context" to "80-value context" everywhere.
- In phase 3 and rule 2, change "the current model's" to "the linear-trend forecast's".
- Remove Weights and Biases from supporting apps, from the topology and from step 6. Step 6 is now: "Monitor training with the notebook's loss plots and check the model against the pass rules on validation data."

How to use this: it is for your voice only. You do the typing and clicking and describe them yourself. These points are the thinking: what you see, what you weigh, what you choose, and why. Say them in your own words and keep them short. Lines marked **(new cell)** are things the idea promises but the repo does not do yet. Write those cells live (code is in the last section) so the video matches your idea.

Real numbers below come from the saved outputs in `chunk.ipynb` and `chunk_model.ipynb`. The baseline (rollout transformer) numbers are not in the files I have, so I do not quote them.

**Your decision, used below:** rule 2 compares against the linear-trend forecast only (a straight line fitted to the last 20 points of the context, then extended). It is simple to explain, and it needs no training, so it is fair on validation. The comparison with the rollout model waits for Task B, on the locked test set. The 10 percent bar stays as it is. (The notebook's `LinearTrendForecaster(window=20)` uses 20 points, so I say 20, not 10.)

Suggested order on screen: `README.md` and `main.ipynb` (step 1), a new first cell in `chunk.ipynb` (step 2), `src/chunking.py` then `chunk.ipynb` (steps 3 and 4), `src/model.py` then `chunk_model.ipynb` (steps 5 and 6).

---

## Step 1. Review the baseline transformer and the data

**Where:** `README.md`, `main.ipynb` (settings cell and the data plot), `src/benchmark.py` (top settings), `src/model.py` (`DegradationTransformer`, only a quick look).

- "This is my earlier model. It reads the last 80 points of a degradation curve and predicts the next 30."
- "It uses one token per point. Each value goes into one of 1,000 bins, and the model predicts the next bin."
- "To get 30 points it rolls out: predict one point, add it to the input, repeat 30 times. After the first step it only sees its own guesses, so errors pile up."
- "The model is small: 3 blocks, 8 heads, embedding size 64, and 7 numbers of metadata about the context. All the settings are in `benchmark.py`: context 80, horizon 30, episodes of 120 points, seed 42."
- "The data are synthetic degradation curves, 120 points each, values between 0 and 15. In this plot I see slow wear, straight rising lines, and curves that bend up near the end. The grey band is one forecast horizon."
- "Two simple forecasts are my floor: repeat the last value, and the linear trend, a straight line fitted to the last 20 points and extended. A learned model has to beat these, or it is not worth using."
- "My idea for this task: if one token covers a chunk of points, 30 steps need only a few rollouts, not 30. Less rollout means less error piling up."
- "This is the first task of a chain. I only build and choose the chunk design and train one model. The fair test against this baseline comes in the next task, on a test set I will not touch here."
- **Check:** the settings cell prints context 80 and horizon 30, and the data plot shows the 100 sample curves with the grey horizon band.

---

## Step 2. Split by whole episodes, prove no leaks, lock the test set

**Where:** a new cell at the top of `chunk.ipynb`, next to `load_benchmark_data()` (it calls `train_test_split` in `src/benchmark.py`).

- "Before I build anything, I fix the data split. I split by whole episodes, never by windows. If windows from one episode were in both train and test, the model could memorise the curve."
- "The repo already splits 80/20 by episode with seed 42. But it only has train and test. If I choose my chunk design on the test set, the test set is no longer a fair judge. So I need a third set."
- "Judgment call: I cut a validation set from the training episodes, about 10 percent. I choose the design on validation. The test set stays locked." **(new cell)**
- "I save the episode IDs of train, validation and test to a file, and I assert that the three sets share no episode. In this data one episode is one machine, there are no machine IDs, so no episode overlap means no machine overlap." **(new cell)**
- "I also check that my locked test set is exactly the benchmark's test set. That way the next task compares on the same episodes." **(new cell)**
- "I print a short hash of the test array and I do not use it again in this task. The next task prints the same hash. Same hash means nobody touched it." **(new cell)**
- "There is no scaler to leak. Each chunk is measured relative to its own first value, so nothing is fitted on all the data."
- "What would change my mind: if the assert fails, I stop and fix the split before anything else."
- **Check:** a printed line like "train 3482, validation 386, test 967, overlap = 0", the assert passes silently, and a hash is printed.

---

## Step 3. Build short, medium and long chunk libraries from the training curves only

**Where:** `src/chunking.py` (read it), then `chunk.ipynb` cells 1 to 10.

- "A chunk is a short piece of the curve. I want each chunk to become one token, picked from a library of typical shapes."
- "First the idea in `chunking.py`. I cut each episode into chunks that overlap by one point. The last point of one chunk is the first point of the next, so I can chain tokens back into a curve."
- "`normalize` removes the level. Every chunk becomes the change relative to its first value, so every chunk starts at zero. The floor of 0.5 stops me dividing by a tiny number."
- "Judgment call, shape and level: I give the model only the shape, not the level. The next chunk always starts at the last known value, so the level is rebuilt by chaining. The cost is that the model cannot see if the machine is at a low or high level. I accept it to keep the vocabulary small."
- "`fit_library` runs k-means. The cluster centres are the tokens. `nearest` finds the closest token for a chunk."
- "`encode` measures each chunk from the rebuilt curve, not the true one. So a small error is corrected by the next token and does not pile up."
- "In the notebook I pick three lengths: 5, 9 and 17 points. That is 4, 8 and 16 steps. Judgment call: these must fit inside the 80-point context and the 30-step horizon, and I want them clearly different. Short is about an eighth of the horizon, medium about a quarter, long about half."
- "I use 256 tokens for each library, so the three designs are compared fairly. More tokens copy the curve better but are harder for a transformer to learn."
- "Important: the library is built from `train` only. I pass `chunk_episodes(train, size)` and nothing else. The printed counts show it: 112,172 short chunks, 54,152 medium and 27,076 long, all from the 3,868 training episodes." *(After your new split, the counts will be a bit smaller. Read what is printed.)*
- "In the plot, each line is a token. Most of them are flat or slowly rising, that is the dark purple bunch near zero. A few go up fast, up to about 10 for short and 17 for long. Those are the jumps in the wear curve."
- **Check:** three libraries are built, the printed training chunk counts match the training set only, and the token plots show a flat bunch plus a few steep rising shapes.

---

## Step 4. Choose one design: reconstruction error, sequence length, wear-onset check

**Where:** `chunk.ipynb` cells 9 to 14, plus a new wear-onset cell. Use the validation episodes for all of it. The saved outputs were computed on the old test set, so numbers on validation will be close but not equal.

- "Now I compare the three designs without training any model. Training three transformers would be slow, and it is a trap: a better design can look worse because of training luck."
- "First, the token statistics. Share of falling tokens: 15 percent for short, 9 percent for medium, 3.5 percent for long. The long library has almost no falling shapes. Wiggles per token: 0.9, 1.7 and 3.4."
- "Tokens used: 201 of 256 for short, 179 for medium, 150 for long. So many tokens are never used. A big library is partly wasted, which is a reason to use fewer tokens later."
- "Chunk error is small for all: 0.007, 0.012 and 0.022. It grows with length because a long chunk has more shape to copy."
- "The best test for my use is the rebuilding test. I encode the true next 30 steps into tokens, chain them back, and compare with the truth. That is the best any chunk model could ever do. Mean error: short 0.053, medium 0.085, long 0.118. The linear trend is 0.47, so every library is far better than a straight line."
- "I see in the plot that the error stays flat over 30 steps for all three libraries, while the linear trend error keeps growing."
- "Now the sequence length. A 30-step forecast needs 8 rollout steps with short chunks, 4 with medium and 2 with long. Each rollout step can add model error. That is the same problem as my baseline, only smaller."
- "So error says short, sequence length says long. This is the judgment call where no number decides. A newcomer would take the lowest error, short. I look at what the forecast is used for."
- "Wear check (new cell): a maintenance manager cares most about the start of fast wear. A missed warning costs more than a false alarm. So I test each design on validation curves: I find where fast wear starts in the true curve and in the decoded curve, and I measure the delay." **(new cell)**
- "My rule is a delay of at most 5 steps. Long chunks are 16 steps wide, so they cannot show a bend that precisely. Medium is 8 steps, so it will be close. Short is 4 steps."
- "I also look at wear shapes from the literature. A machine usually goes through running-in, steady wear, and then fast wear-out before failure. In the example curves I see all of these: a steady line, an early fast rise then a slow part, and a curve that bends up near the end. I check that the library has shapes for each stage." *(Mention a source only if you have really read it.)*
- "Decision: I choose the medium design. Short has the lowest error but needs twice as many rollouts. Long loses the onset and is more than twice as wrong as short. Medium keeps the bend and needs only 4 rollouts. For the model I use 8 points, 7 steps, and 128 tokens: in the medium library only 179 of 256 tokens were used, so 128 is enough and easier to learn."
- "What would change my mind: if the medium onset delay is above 5 steps, I switch to short and accept more rollout steps."
- **Check:** a table with the three designs on error, rollout steps and onset delay, a plot showing short below medium below long, and one design stated as the choice with the reason.

---

## Step 5. Set pass rules, then train a transformer on chunk tokens

**Where:** `src/model.py` (add `ChunkTransformer` at the end), then `chunk_model.ipynb` cells 1 to 6.

- "Before I train anything, I write down what 'good enough' means. If I wrote it after, I could fit it to my result."
- "Rule 1: next-token accuracy must beat always guessing the most common token. Most chunks are flat, so that is a strong baseline." **(new cell)**
- "Rule 2: the decoded 30-step error on validation must be at most 10 percent above the linear-trend forecast. The linear trend fits a line to the last 20 points and extends it. I use it because it is simple to explain. The comparison with my rollout model waits for Task B."
- "Rule 3: the validation loss must flatten and not go up."
- "Now the model, in `model.py`. I add `ChunkTransformer` at the end of the file. I do not rewrite attention. I reuse `TokenPositionEmbedding` and `TransformerBlock` from the baseline."
- "The input is a sequence of chunk token IDs. The output is the logits for the next chunk token. I take only the last position, so I do not need a causal mask."
- "I tie the output weights to the embedding. It saves parameters and works well with a small vocabulary. The forward method accepts metadata and mask and ignores them, so the existing `Learner` trains it without changes."
- "Next, the settings. Chunk size 8 points, 128 tokens, and 11 chunks of context: 79 divided by 7 steps. The model has 4 blocks, 4 heads and embedding 128."
- "Training pairs: I cut each episode at all 7 possible offsets, so every point can be a chunk boundary. That gives 139,248 training pairs. It is more data for the same curves."
- "A random guess over 128 tokens has a loss of 4.85. That is the line to beat. It is also my sanity check."
- "Compute: 2 epochs, batch size 256, about 1,088 steps. It runs in a few minutes on my laptop. That is why I chose one design before training, not three."
- **Check:** the three rules are written in a cell before the training cell; the model prints 808,832 parameters; the data cell prints "11 context chunks, 139,248 training pairs, uniform-guess loss 4.85".

---

## Step 6. Monitor training with the notebook's loss plots and check the model against the pass rules on validation data

**Where:** `chunk_model.ipynb` cell 6 (the live loss plot from `ProgressCallback`), then cells 8 to 11 (the benchmark, the error by step plot, example forecasts).

- "I watch the loss plot in the notebook during training. I look for three things: does the loss flatten, is there a gap between train and validation, and does the validation loss start to rise."
- "At the beginning the training loss is very high, over 50. That is the tied embedding giving large logits at the start. It drops in about 50 steps."
- "Now I read the curve. The training loss is about 3.2 at step 200 because it still includes the early spike. By step 400 it is about 2.1, and from there train and validation loss are both flat at about 2.0 until step 1,088. The last values are train 2.0007 and test 1.9923. They sit on top of each other."
- "Flat and no gap: the model has finished learning and is not overfitting. Rule 3 passes."
- "What other patterns would mean, and what I would do. If the validation loss went up while the train loss kept going down, that is overfitting. I would stop earlier and keep an earlier checkpoint, or make the model smaller. If there was a big gap but no rise, I would add more data or a simpler model. If both were still going down, I would train longer, if it fits in a few minutes on my laptop."
- "2.0 is far below 4.85, the random guess. So the model learned something. But the loss alone does not tell me if the forecasts are useful."
- "Rule 1: I compute the accuracy of the model on validation and compare it with the share of the most common token." **(new cell)** *(Read the real numbers from your run.)*
- "Rule 2: I decode 30-step forecasts from 80-point contexts and score them on the validation episodes, next to the linear-trend forecast."
- "In my earlier run on the old held-out set, the chunk transformer had MAE 0.600 and the linear trend 0.538. That is 11.5 percent above, just outside my 10 percent bar. RMSE is 1.28 against 1.07."
- "In the plot, the chunk transformer is better in the first 7 steps, which is the first chunk. Then it falls behind the linear trend. The same problem as my baseline: later chunks build on its own guesses."
- "Good news: the bias is 0.02, the linear trend has -0.25. The chunk model does not underestimate rising curves. That matters for missed warnings."
- "Judgment call: is it healthy enough to compare? The training is healthy, but if the 11.5 percent holds on validation, rule 2 fails. I am honest about it. I do not loosen the 10 percent bar after seeing the result."
- "Options to fix: use the probability-weighted average of the chunks instead of the top one, which is smoother. Or a shorter chunk, or labels that do not punish a close shape as wrong."
- "Decision: if the chunk model is within 10 percent of the linear trend on validation, I call it ready for Task B. If it is about 11.5 percent worse, I have two honest options. One: I say it is not ready yet, and I name the fix I will try first, the probability-weighted decoding. Two: I reason that it wins in the first 7 steps and has almost no bias, which matters for missed warnings, so it is worth a fair comparison in Task B, but I say clearly that it failed rule 2 over 30 steps. I do not change the bar to make it pass."
- "I look at four example forecasts against the truth. I check that the chunk forecast follows the bend and not just a flat line."
- "The test set stays locked. I print its hash once more and it matches the one from step 2."
- **Check:** the notebook loss plot shows train and validation loss flat at about 2.0 with no gap; a summary table with the three pass rules, each marked pass or fail; example forecast plots; the test hash matches the one printed in step 2.

---

## Numbers to check

I could not read these from the files. Please check them when you run.

| What | Value I used | Why it is a guess |
|---|---|---|
| Number of episodes in your file | 4,835 (3,868 train + 967 test); README still says 5,000 and 4,000/1,000 | I worked it out from the printed shapes; 165 were probably removed as oscillating |
| Validation size | 10% of training: 386 episodes, 3,482 left for training | my choice; the chunk counts will drop about 10% |
| Onset tolerance | 5 steps | from the idea; short is 4 steps wide, medium 8, long 16, so medium may fail |
| Error margin (rule 2) | 10% above the linear-trend forecast | your decision |
| Chunk transformer vs linear trend | MAE 0.6001 vs 0.5381 (+11.5%) | from the old test run; validation numbers will differ a little |
| Rollout model score | not stated | main.ipynb outputs are empty and the weights are not in my copy |
| Training time | "a few minutes on my laptop" | not printed anywhere |
| Most common token share and token accuracy | not stated | not computed in the repo |
| Literature on wear stages | running-in, steady wear, wear-out | standard wear-curve idea; only cite a paper you know |

---

## Gaps between the repo and the idea

| # | Idea says | Repo does | One-line fix |
|---|---|---|---|
| 1 | Split by episode, three sets, IDs saved, overlap assert | `train_test_split` splits by episode (seed 42) but only train/test, no saved IDs, no assert | Add the split cell (code below): carve 10% validation from train, `np.savez` the IDs, assert empty overlaps |
| 2 | Hash of the test file, locked | No hash anywhere | Print `hashlib.sha256(test.tobytes()).hexdigest()[:16]` once now and again at the end of the notebook |
| 3 | Machines do not overlap | No machine IDs in the data | Say one episode is one machine, or do not claim a machine check |
| 4 | Libraries from training only | True in `chunk.ipynb` cell 4 and in `chunk_model.ipynb` | Keep; print the chunk count to show it |
| 5 | Choose design without touching test | `chunk.ipynb` cells 9, 12, 14 all use `test`; `chunk_model.ipynb` uses `test` as `valid_dataset` and for the loss curve | Replace `test` with the validation array everywhere in Task A; use test only in the next task |
| 6 | Exactly three chunk lengths, one is chosen | Three are tested (5, 9, 17 points, K=256), but the model notebook trains 8 points and K=128, which was never compared | Set `SIZES["medium"] = 8` and `K = 128` in `chunk.ipynb`, rerun, and make `chunk_model.ipynb` read the chosen size from one place |
| 7 | Wear-onset check with labels | No onset code; the .npy has no onset labels (the generator is not in the repo) | Detect onset on the true and the decoded curve with one detector and use the difference (code below) |
| 8 | Pass rules written before training | None in the notebook | Add a markdown or code cell with the three rules before the training cell |
| 9 | Most-common-token baseline | Not computed. The loss is compared only with uniform guess (4.85) | Compute accuracy of always predicting the most frequent training token on validation; compare with model accuracy |
| 10 | Rule 2: at most 10% above the linear-trend forecast on validation | Not computed on validation; on the old test run the chunk model is 11.5% above (0.6001 vs 0.5381) | Add `LinearTrendForecaster(window=20)` to the validation benchmark and print the ratio chunk / linear trend |
| 11 | Context of 100 values | Repo uses 80 points | Change the form to 80 (see the note at the top) |
| 12 | Validation loss "flattened" | Loss is evaluated 7 times only (every 200 steps + epoch ends), on the test set, so a late rise could be hard to see | Evaluate every 100 steps on validation; the curve is then clearer |
| 13 | README | README is out of date: 5,000 episodes, 4,000/1,000 split | Update the numbers or skip the README on camera |

Other things I noticed (not blockers):

- **Selection on test is the main leakage risk.** Design choice (`chunk.ipynb`) and monitoring (`chunk_model.ipynb`) both used test data. The same pattern is in `main.ipynb` for the baseline. The fix in gap 5 removes it for this task.
- **`chunking.py`:** `fit_library` uses `n_init=1`, so one bad k-means start can give worse tokens; use `n_init=5` or at least say the seed is fixed. K-means averages rare steep chunks, which can soften sudden jumps, relevant for early warning. Relative change divides by the start value (floor 0.5), so low-level chunks give very large changes (tokens up to +17).
- **`chunking.py` vs `ChunkTokenDataset`:** the library is fitted on chunks cut at offset 0 only, while the dataset tokenises at all 7 offsets, and it uses `chunk_episodes` (true start) not `encode` (rebuilt start). It is consistent with `ChunkLearner.predict`, so not a bug, just worth knowing.
- **`chunk.ipynb` plots:** the rebuilt curves end a few points before the true curve (116, 112 points), because only whole chunks are used. Say it on camera so it is not read as an error.
- **`model.py`:** `ChunkTransformer` is already in the file; on camera you add it. There is a stray comment `# export learner.py` before it. Attention has no causal mask, which is fine because only the last position is used. The first loss is over 50 because the tied embedding starts with large values.
- **`ChunkLearner.predict`:** default decoding is `argmax`. The `"mean"` option is never tried; it is the first fix to test if rule 2 fails.
- **`chunk_model.ipynb` cell 11:** `default_rng()` has no seed, so example forecasts change every run. Use `default_rng(SEED)`.
- **Next task:** windows from the same episode are not independent (11 per episode). The paired test should group by episode.

### Code to type for the new cells

Split, IDs, overlap assert, hash (step 2):

```python
import hashlib
import numpy as np
from src.benchmark import SEED, TRAIN_FRACTION, load_synthetic_episodes, load_benchmark_data

episodes = load_synthetic_episodes()
order = np.random.default_rng(SEED).permutation(len(episodes))
n_train_all = int(TRAIN_FRACTION * len(episodes))
train_all, test_ids = order[:n_train_all], order[n_train_all:]
n_val = int(0.1 * len(train_all))
val_ids, train_ids = train_all[:n_val], train_all[n_val:]

assert not (set(train_ids) & set(val_ids)), "train and validation share episodes"
assert not (set(train_ids) & set(test_ids)), "train and test share episodes"
assert not (set(val_ids) & set(test_ids)), "validation and test share episodes"
np.savez("split_ids.npz", train=train_ids, val=val_ids, test=test_ids)

train, val, test = episodes[train_ids], episodes[val_ids], episodes[test_ids]
assert np.array_equal(test, load_benchmark_data()["test"])   # same locked test set as the benchmark
print(len(train), len(val), len(test), "overlap = 0")
print("test hash:", hashlib.sha256(np.ascontiguousarray(test).tobytes()).hexdigest()[:16])
```

Onset check (step 4). It uses one detector on both curves, so the detector's own bias cancels. Tune `factor` on training curves.

```python
def onset(curves, win=5, factor=2.0, early=30):
    step = np.diff(curves, axis=1)
    smooth = np.stack([np.convolve(s, np.ones(win) / win, "valid") for s in step])
    base = np.maximum(np.median(smooth[:, :early], axis=1, keepdims=True), 1e-3)
    hit = smooth > factor * base
    hit[:, :early] = False
    return np.where(hit.any(1), hit.argmax(1) + win // 2, -1)

for name, lib in libraries.items():
    ids = encode(val, lib)
    decoded = np.concatenate([val[:, :1], decode(ids, val[:, 0], lib)], axis=1)
    n = decoded.shape[1]
    true_on, dec_on = onset(val[:, :n]), onset(decoded)
    ok = (true_on >= 0) & (dec_on >= 0)
    delay = np.abs(dec_on[ok] - true_on[ok])
    print(f"{name:6s} median onset delay {np.median(delay):.1f} steps, within 5: {(delay <= 5).mean():.0%}")
```
