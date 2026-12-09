# Narration guide: chunker design (about 43 minutes)

For my voice only. I type and click, and I describe it in my own words. These are the thinking points: what I see, what I weigh, what I choose, and why. I say them slowly. This covers only the chunker: `src/chunking.py` and `chunk.ipynb`. There is no model training.

The cell numbers are the positions in `chunk.ipynb`, counting the first cell as cell 0.

**Time budget (43 min):** step 1: 6, step 2: 10, step 3: 5, step 4: 5, step 5: 17.

**One visual:** the true curve and its decoded version for each design (cell 12). The rest are small tables.

**Order on screen:** `main.ipynb` or `README.md` briefly (step 1), `src/chunking.py` (step 2), `chunk.ipynb` (steps 3 to 5).

---

## Step 1. The problem and the idea (6 min)

- "My baseline model reads the last 80 points of a degradation curve, one token per point, and predicts the next 30. It rolls out: predict one point, add it to the input, repeat 30 times. After the first step it only sees its own guesses, so errors pile up."
- "My idea: let one token cover a chunk of points. Then 30 steps need only a few rollout steps, not 30."
- "A chunk is a short piece of the curve. I do not store raw values. I store the change relative to the start of the chunk. Then I group similar shapes with k-means. The cluster centres are the codebook: a fixed list of typical shapes. Each shape is one token."
- "The normalisation is fixed: each chunk is divided by its own start value. So a chunk that goes from 2 to 3 and a chunk that goes from 10 to 15 both become 'up by 50 percent'. They are the same token. The library learns shapes, not levels. The level comes back when I chain the tokens, because each chunk starts where the last one ended."
- "In this task I only design the chunker and choose a design. I do not train a model. Training a model on the chosen chunks is the next task."
- **Check:** I can say the idea in two sentences.

## Step 2. Walk through `src/chunking.py` (10 min)

- "`FLOOR = 0.5`: I never divide by a start value smaller than 0.5. Without it, a chunk that starts near zero would give a huge relative change."
- "`normalize(chunks, start)`: `(x - x0) / x0`, so every chunk starts at 0. This is the relative-change idea in code."
- "`chunk_episodes(episodes, size)`: it slides a window of `size` points over each episode and moves by `size - 1` points. So neighbouring chunks share one point: the last point of one chunk is the first point of the next. That is why tokens can be chained back into a curve."
- "Chunk length: 4 points is 3 steps, 8 points is 7 steps, 16 points is 15 steps. Longer chunks give shorter token sequences, but each token must copy more shape."
- "`fit_library(chunks, k)`: k-means with `k` clusters. The centres are the tokens, so `k` is the size of the codebook. I use 128 for all designs, so the comparison is fair. A caveat: `n_init=1`, so one k-means start. The seed is fixed, and the result is repeatable to about 6 decimals."
- "`nearest`: the closest token for a chunk."
- "`encode`: it turns a curve into token IDs. Each chunk is measured from the rebuilt curve so far, not from the true one. So the next token corrects the error so far, instead of letting it pile up."
- "`decode`: it chains the tokens into a curve, starting from a known start value."
- "`Chunker` (new, at the end of the file): one object that holds the library and its settings: chunk length, number of tokens, seed, floor, and the normalisation. It has `fit` (training episodes only), `encode`, `decode`, `save` and `load`. It reuses the functions above, it does not copy them. A training loop will not rebuild the library. It will load this one object."
- **Check:** the functions, and one sentence about what each one does.

## Step 3. Episode-level split, leak checks and test hash (5 min)

**Where:** `chunk.ipynb`, cells 1 to 3.
- Cell 1 (code): imports and config. `SIZES = {"short": 4, "medium": 8, "long": 16}`, `K = 128`.
- Cell 2 (markdown): "Split by whole episodes: train, validation, test".
- Cell 3 (code): the split.

- "I split by whole episodes, never by windows. If windows from one episode were in both train and test, shapes could be memorised."
- "The benchmark already has a train and a test set, split with seed 42. I keep that test set exactly as it is. I cut a validation set, 15 percent of the training episodes. I choose my design on validation. The test set stays locked."
- "I save the IDs to `splits/`, and I assert that no episode is in two sets. One episode is one machine here, because there is no machine ID. So no shared episode means no shared machine."
- "I assert that my test set equals the benchmark's test set, and I print two hashes of it. A later comparison prints the same hash. Same hash means nobody touched it."
- **Check:** "train 3288, validation 580, test 967 (locked), overlap = 0" and two hashes. Test-file hash on my data: `7c87f47b…9092`.

## Step 4. Build the three libraries from training data only (5 min)

**Where:** `chunk.ipynb`, cells 4 and 5.
- Cell 4 (markdown): "Build the three libraries (training episodes only)".
- Cell 5 (code): the train-only assert and the loop over the three sizes.

- "Three designs: 4, 8 and 16 points. They fit inside the 80-point context and the 30-step horizon, and they are clearly different."
- "The libraries are built from `train` only. The assert checks that `train` is exactly the training episodes from the split. If the library saw validation or test curves, the comparison would be unfair."
- "Printed: 128,232 short chunks, 55,896 medium and 23,016 long, all into 128 tokens."
- **Check:** three lines with the chunk counts, and no error from the assert.

## Step 5. The decision: bar first, then table, plot, choice, export (17 min)

**Where:** `chunk.ipynb`, cells 6 to 15.
- Cell 6 (markdown): the design bar and the column definitions.
- Cell 7 (code): the decision table.
- Cell 8 (code): PASS/FAIL per design.
- Cells 9 and 10 (markdown, code): the reference table, real chunks against tokens.
- Cells 11 and 12 (markdown, code): the plot, true and decoded.
- Cell 13 (markdown): the decision.
- Cells 14 and 15 (markdown, code): save and reload the chunker.

**5a. The bar, before the table (cell 6, 3 min)**
- "Before I look at any number, I write down what a good design must do. If I decided after, I could fit the bar to the result."
- "Four bars. Accuracy: the rebuild error is at most half of the linear-trend error. Decreasing: at most 10 percent of the tokens are decreasing. Zigzag: at most 10 percent of the tokens are zigzag. Coverage: at least 64 of the 128 tokens are used."
- "Rebuild error is the best any model of this design could do: I encode the true next 30 steps, decode them, and compare. Decreasing and zigzag are plausibility checks. Wear goes up. A token that goes down, or wiggles up and down, is not a believable wear shape. Decreasing means the token ends below where it starts. Zigzag means the direction changes at least twice inside the token."
- "Tokens per context is not a bar. It is a trade-off: fewer tokens means fewer rollout steps later."

**5b. The table (cell 7, 4 min)**

| design | points | rebuild MAE | linear-trend MAE | decreasing | zigzag | tokens used (of 128) | tokens per context |
|---|---|---|---|---|---|---|---|
| short | 4 | 0.053 | 0.472 | 0.164 | 0.109 | 100 | 26 |
| medium | 8 | 0.093 | 0.472 | 0.062 | 0.352 | 82 | 11 |
| long | 16 | 0.129 | 0.472 | 0.016 | 0.516 | 75 | 5 |

- "Error: 0.053, 0.093 and 0.129. All are far below a straight line, 0.472."
- "Decreasing: short 16 percent, medium 6 percent, long 2 percent. Longer chunks have fewer decreasing tokens."
- "Zigzag goes the other way: short 11 percent, medium 35 percent, long 52 percent. A longer chunk has more room for wiggles."
- "Coverage: 100, 82 and 75 tokens used, all above 64."

**5c. PASS or FAIL (cell 8, 3 min)**
- "Accuracy limit: 0.5 times 0.472 is 0.236. All three pass."
- "Short: accuracy PASS, decreasing FAIL (16.4 against 10), zigzag FAIL (10.9 against 10), coverage PASS. Medium: PASS, PASS, FAIL (35.2), PASS. Long: PASS, PASS, FAIL (51.6), PASS."
- "So no design passes all four. I do not change the bar."

**5d. Is the zigzag bar fair? (cells 9 and 10, 3 min)**
- "I check the data itself. Real validation chunks are zigzag too: 22 percent of the short chunks, 68 percent of the medium and 81 percent of the long. The tokens that replace them zigzag much less: 1, 5 and 28 percent. The decreasing numbers are 19, 13 and 8 percent for real chunks, and 12, 7 and 1 percent for tokens."
- "So the data has noise, and a longer chunk contains more of it. The tokens are averages, so they smooth the noise. A zigzag bar of 10 percent on the tokens is hard to meet for long chunks. I say this clearly, and I still keep the bar."

**5e. The plot and the decision (cells 12 and 13, 3 min)**
- "Here are two validation curves, true and decoded. Short and medium follow the small wiggles and the bends. Long cuts the corners and smooths them."
- "Decision: medium. It passes three of four bars, like long. Compared with long it has lower error, 0.093 against 0.129, it uses more of the codebook, 82 against 75, and it follows the bends. The price is 11 tokens per context instead of 5. Compared with short it halves the sequence, 11 against 26, and it passes the decreasing bar. I say clearly that medium is a trade-off, not a pass: it fails the zigzag bar."
- "What would change my mind: a design with fewer zigzag tokens that keeps the error low, for example a different number of tokens or a smoother chunk."

**5f. The chunker export and what comes next (cells 14 and 15, 1 min)**
- "The export is not a file for me to read. It is the library plus its settings in one object. I build a `Chunker` for the medium design on training data, save it to `models/chunker_8pts_K128.npz`, load it again, and assert that the reloaded one gives the same tokens. This object is what the training loop will load."
- "Next task: train a model that predicts the next chunk token, and compare it fairly with the baseline on the locked test set."
- **Check:** the bar is stated before the table, the table has three rows, the plot, the decision, and the "saved ... same tokens" line.

---

## Numbers to check

| What | Value | Note |
|---|---|---|
| Split (train / validation / test) | 3288 / 580 / 967 | 4,835 episodes |
| Test-file SHA-256 | `7c87f47b23a71d0bbf65cf645bf12039f3e8ac8defc95bf08e53441d43bb9092` | same on every run |
| Bar | error ≤ 0.5 × linear trend; decreasing ≤ 10%; zigzag ≤ 10%; coverage ≥ 64 of 128 | fixed before the table |
| Linear-trend MAE | 0.472 | limit 0.236 |
| Rebuild MAE (short, medium, long) | 0.053, 0.093, 0.129 | |
| Decreasing share of tokens | 0.164, 0.062, 0.016 | |
| Zigzag share of tokens | 0.109, 0.352, 0.516 | |
| Tokens used of 128 | 100, 82, 75 | |
| Tokens per 80-step context | 26, 11, 5 | |
| Real chunks decreasing / zigzag | 0.193 / 0.220, 0.131 / 0.683, 0.079 / 0.813 | validation |
| Decoded chunks decreasing / zigzag | 0.124 / 0.010, 0.073 / 0.045, 0.009 / 0.280 | validation |

**Bar result:** short fails decreasing and zigzag. Medium fails zigzag only. Long fails zigzag only. None passes all four.

## Where the metric definitions come from

Decreasing and zigzag are my own definitions from the earlier version of this notebook ("falling" and "wiggles", commit `6ffef42`). Decreasing: the token ends below its start. Zigzag: the number of direction changes inside the token, counted with `np.diff(np.sign(np.diff(token)))`, is at least 2. My old table printed the average number of direction changes, and now I use the share with at least 2.

## Things to know

- Running `chunk.ipynb` creates `splits/` and `models/chunker_8pts_K128.npz`. Neither goes into git (`models/` is ignored).
- k-means is repeatable only to about 6 decimals, so the library check uses a tolerance. The reload check is exact.
- `main.ipynb` and the README still show the old 5,000 / 4,000 / 1,000 numbers. I do not stay on them.

## Optional: bring back the wear-onset check as a fourth criterion

- A maintenance user cares most about where fast wear starts (the bend), so a fifth bar could be: the bend in the decoded curve is within 5 steps of the true bend.
- It needs curves with a known bend. The data has no bend labels, so I would simulate a few hundred curves where I choose the bend, starting from validation levels.
- I would use one simple detector on the true and the decoded curve, and report the share of curves within 5 steps for each design.
- Long chunks (15 steps) would be the most at risk on this bar.
