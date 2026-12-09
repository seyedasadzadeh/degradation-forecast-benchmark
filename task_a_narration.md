# Task A narration guide (short version, 45 minutes)

For my voice only. I type and click, and describe it in my own words. These are the thinking points: what I see, what I weigh, what I choose, and why. Say them slowly and keep them short. The numbers come from a real run on my data (4,835 episodes). They can change a little each run, so I read what is on the screen.

**Form edits:** context is 80 (not 100). Rule 2 compares with the linear-trend forecast (not the current model). No Weights and Biases: step 6 is "Monitor training with the notebook's loss plots and check the model against the pass rules on validation data". Designs are 4, 8 and 16 points, all with 128 tokens. There is no onset check.

**Time plan:** step 1 about 5 min, step 2 about 4, step 3 about 5, step 4 about 6, step 5 about 8, step 6 about 12. Training takes about 1 minute on a fast CPU, so it may take 2 to 5 minutes on my laptop. I talk about the settings while it runs.

**Three visuals only:** (1) true and decoded curves for the three designs, (2) the train and validation loss plot, (3) forecasts of the chunk model and the linear trend.

---

## Step 1. Review the baseline transformer and the data (`README.md`, `main.ipynb`, `src/benchmark.py`)

- "This is my earlier model. It reads the last 80 points and predicts the next 30. It uses one token per point and rolls out: predict one point, add it to the input, repeat 30 times. After the first step it only sees its own guesses, so errors pile up."
- "The data are synthetic degradation curves, 120 points each. Settings: context 80, horizon 30, seed 42."
- "My floor is simple forecasts, like the linear trend: a straight line through the last 20 points. A learned model has to be close to it, or it is not worth using."
- "My idea: if one token covers a chunk of points, 30 steps need only a few rollout steps. Less rollout, less error piling up."
- "This task builds and chooses the chunk design and trains one model. The fair test against the baseline is the next task, on a test set I do not touch here."
- **Check:** settings print context 80 and horizon 30.

## Step 2. Split by whole episodes and lock the test set (`chunk.ipynb`, split cell)

- "I split by whole episodes, never by windows. Windows from one episode in both train and test would let the model memorise the curve."
- "The benchmark already has train and test. I keep that test set exactly as it is. I cut a validation set, 15 percent of the training episodes, and choose the design on validation. The test set stays locked."
- "I save the IDs, and I assert that no episode is in two sets. One episode is one machine here (there is no machine ID), so no shared episode means no shared machine."
- "I assert my test set equals the benchmark's test set, and I print a hash of it. Task B prints the same hash. Same hash means nobody touched it."
- **Check:** "train 3288, validation 580, test 967 (locked), overlap = 0", two hashes printed. The test-file hash on my data is `7c87f47b…9092`.

## Step 3. Build short, medium and long libraries from training data only (`src/chunking.py`, `chunk.ipynb`)

- "A chunk is a short piece of a curve. Each chunk becomes one token, taken from a library of typical shapes."
- "In `chunking.py`, chunks overlap by one point: the last point of one chunk is the first point of the next. So tokens can be chained back into a curve."
- "`normalize` removes the level: each chunk is the change relative to its first value. Judgment call: the model sees only the shape, not the level. The level is rebuilt by chaining. The cost is that it cannot see a low or high level. I accept that to keep the vocabulary small."
- "`fit_library` is k-means. The centres are the tokens. `nearest` finds the closest token. `encode` measures each chunk from the rebuilt curve, so a small error is fixed by the next token and does not pile up."
- "Three designs: 4, 8 and 16 points (3, 7 and 15 steps). All have 128 tokens, so the comparison is fair. They fit inside the 80-point context and the 30-step horizon."
- "The libraries use `train` only, and an assert checks it: 128,232 short chunks, 55,896 medium and 23,016 long."
- **Check:** three lines with the chunk counts, and no error from the assert.

## Step 4. Choose one design, without training (`chunk.ipynb`: table, plot, decision)

- "I compare the designs on validation and train nothing. Training three transformers is slow, and a better design can look worse because of training luck."
- "Rebuild error: I encode the true next 30 steps into tokens, chain them back, and compare with the truth. It is the best any model of this design could do. Short 0.053, medium 0.093, long 0.129. The linear trend is 0.472, so all three are far better than a straight line."
- "Sequence length: for an 80-point context the model reads 26 tokens (short), 11 (medium) or 5 (long). To forecast 30 steps it needs 10, 5 or 2 rollout steps. Each rollout step can add model error."
- "Tokens used: 100, 82 and 75 of 128. Many tokens are never used, so 128 is enough."
- "So error says short and rollout length says long. No number decides, this is a judgment call. A newcomer takes the lowest error. I look at both."
- **Visual 1:** "Here are two validation curves, true and decoded. Short and medium follow the wiggles and the bend. Long cuts the corners and smooths them."
- "Decision: medium. Short needs twice the rollout steps. Long has more than twice the error of short. Medium keeps the shape with 5 rollout steps. It is also the design of the model I train next: 8 points, 128 tokens. What would change my mind: if the trained medium model fails my pass rules, I try short."
- **Check:** one table with three rows, one plot, one decision written in the markdown cell.

## Step 5. Set pass rules, then build the chunk transformer (`src/model.py`, `chunk_model.ipynb`)

- "Before training, I write down what good enough means. If I wrote it after, I could fit it to my result."
- "Rule 1: next-token accuracy beats always guessing the most common training token. Rule 2: the decoded 30-step error on validation is at most 10 percent above the linear-trend forecast. Rule 3: the validation loss flattens and does not rise: the last 3 evaluations are within 0.02 of the 3 before, and not more than 0.02 above the lowest."
- "`ChunkTransformer` in `model.py` reuses the embedding and the transformer blocks of my baseline. The input is chunk token IDs. The output is the logits of the next chunk token, from the last position only, so I need no causal mask. The output weights are tied to the embedding. It accepts metadata and mask and ignores them, so the existing `Learner` trains it."
- "Settings: chunk 8 points, 128 tokens, 11 chunks of context (79 divided by 7). 4 blocks, 4 heads, embedding 128, 808,832 parameters."
- "I load the saved IDs, check again that there is no overlap, and print the test hash. It matches step 2. I never load the test curves here."
- "Training pairs: each episode is cut at all 7 offsets, so every point can be a chunk boundary. That gives 118,368 training pairs and 20,880 validation pairs. A random guess over 128 tokens has loss 4.85. That is the line to beat."
- **Check:** "11 context chunks, 118,368 training pairs, uniform-guess loss 4.85", and the rules are written before the training cell.

## Step 6. Train, watch the loss plot, check the rules on validation (`chunk_model.ipynb`)

- "2 epochs, batch 256, about 926 steps. I look at three things in the loss plot: does it flatten, is there a gap between train and validation, does validation go up?"
- **Visual 2:** "The loss drops fast and goes to about 2.0, far below 4.85. Train and validation are close. At the very end validation goes up a little."
- **Rule table, my real run:**
  - Rule 1 PASS: accuracy 0.328 against 0.200 for the most common token.
  - Rule 2 FAIL: MAE 0.606 against a limit of 0.560. The linear trend is 0.509, so the chunk model is about 19 percent worse.
  - Rule 3 FAIL: last 3 losses average 2.036, the 3 before 2.026, and the lowest was 1.995. The loss is flat but ends 0.04 above the lowest, so it rises a little.
- "I say clearly: two of three rules fail. I do not move the bars after seeing the result."
- **Visual 3:** "Forecasts on two validation episodes. On the left, a smooth curve: both forecasts are close. On the right, a sharp bend: the linear trend misses it, and the chunk model follows the bend but overshoots."
- "Judgment call: is it ready for Task B? It beats a guess and it catches the bend that a straight line misses, but over all windows it is worse than the linear trend, and the loss starts to rise at the end. So I say: not ready yet. The first things I try next: the probability-weighted decoding (`decoding='mean'`), which is smoother, and stopping at the lowest validation loss. I say these are new choices, and I check them against the same rules."
- "The test set stays locked. I print its hash once more and it matches the one from step 2."
- **Check:** loss plot, the pass or fail table with numbers, the forecast plot, and the same test hash.

---

## Numbers to check on screen

| What | My run | Note |
|---|---|---|
| Split | 3288 / 580 / 967 | 4,835 episodes |
| Test file hash | `7c87f47b23a71d0bbf65cf645bf12039f3e8ac8defc95bf08e53441d43bb9092` | same in both notebooks |
| Rebuild MAE (short, medium, long) | 0.053, 0.093, 0.129 | linear trend 0.472 |
| Context tokens, rollout steps | 26 / 10, 11 / 5, 5 / 2 | |
| Tokens used of 128 | 100, 82, 75 | |
| Rule 1 | 0.328 vs 0.200 | PASS |
| Rule 2 | 0.606 vs limit 0.560 | FAIL |
| Rule 3 | 2.036 vs 2.026, lowest 1.995 | FAIL |

Training is not fully repeatable, so rule numbers can move in the third digit. Rule 3 is the closest to the line.

## Things to know

- The `LinearTrendForecaster` in the notebooks uses 20 points (`window=20`), so I say 20.
- Rule 3 reads the losses from `learner.history`. The key is named `test_loss` in the code, but it is the validation loader here.
- `model.py` has a stray comment `# export learner.py` before `ChunkTransformer`. The attention has no causal mask, which is fine because only the last position is used.
- Not shown in the slim version (cut for time): token statistics, an onset check, extra benchmark plots. I can say: "I tested only what the decision needs."
- `main.ipynb` and the README still use the old 5,000 / 4,000 / 1,000 numbers. I do not open them for long.
