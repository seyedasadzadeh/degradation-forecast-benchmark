# Narration: designing the chunk library

*Spoken script, about 35 minutes. The minute estimates assume a calm pace of about 125 words per minute. Stage notes are in italics.*

## 1. Opening (about 3.5 minutes)

Indeed, in this work, my baseline model reads a context window of a degradation curve, one token per point, and predicts the next token. For forecasting, it rolls out: predict one point, add it to the input, and repeat. For example, 30 times, to cover the forecasting horizon.

So I start from this time series transformer that predicts machine degradation, one value at a time. My idea here is to let one token cover a chunk of points. The reason is to capture signatures, or short-term trajectories, in the degradation time series, and by that, to improve the forecasting.

A chunk is a short piece of the curve. I do not store raw values. I store the change relative to the start of the chunk. Then I group similar shapes with k-means clustering, and the cluster centres are the codebook, kind of the tokens, the shapes that we want to work with and predict.

The normalisation is fixed: each chunk is divided by its own start value. So a chunk just carries the shape of a small trajectory. The library actually learns shapes, not levels. The level comes back when I chain the tokens, because each chunk starts where the last one ended. And that is an important decision, because that is what lets us chain consecutive tokens.

In this work, I only design the chunker and choose a design. I do not train a model. Training a model is the next step.

*(open the repo and the main notebook, `main.ipynb`)*

Here we are in the repo, the starting point for my work. The first thing I do is give a walkthrough of the main notebook, which implements the next-value prediction with the transformer. And I want to show some issues that we can see with this transformer, the ones we want to fix by replacing some parts with a chunk-based approach.

*(scroll down to the training episodes plot)*

This plot shows some of the training episodes used for this transformer. As we can see, these are noisy degradation episodes. They start from a low degradation level and end up with a value around 14 or 15 at most. The idea of degradation prediction is to take a context window, the first 80 points of the trajectory, and then predict the next 30 points.

*(scroll down to the test MAE by forecast step plot)*

In this plot, you can see the error of different forecasters with respect to the horizon, or steps ahead. We can see that this rollout transformer, even compared to very simple methods like the linear trend forecast or just repeating the last value, actually fails. It does not show satisfactory, or even basic, forecasting capability over the horizon. So we want to improve that.

## 2. Walkthrough of `chunking.py` (about 5 minutes)

*(open `src/chunking.py`)*

The next file I want to visit is the helper functions for the chunks that come with this repo. This file contains the implementation of the chunking functions that we need. There are six of them, and they are plain functions, nothing more.

**Normalise.** The first function is `normalize`. For every chunk, it measures the change relative to the start point, and it divides by the start value. If the start value is very small, it divides by a floor of 0.5 instead, just to avoid dividing by a very small number. One small detail: it first subtracts the start value, so every normalised chunk starts at 0. And by that, it gives us the relative change. This is the normalisation I mentioned in the opening.

**Chunk episodes.** The next function is `chunk_episodes`. It gets the episodes and a chunk size, and what it does is run a sliding window and divide each full episode into chunks of that size. The important point here is that the last point of each chunk is the starting point of the next chunk. That is a deliberate design decision, because we want consecutive chunks to be chainable. And to chain them, we don't want to store the absolute level of the chunks. By making this decision, we don't need any parameter for the level of the chunks in our transformer model. That makes it much easier to work with the episodes and the chunks.

**Fit library.** The third function is `fit_library`, which applies k-means clustering on all the chunks that we have. Chunks of a given size get clustered according to their similarity in shape, and it returns the cluster centres as the tokens, the typical shapes of the degradation. So this function builds the chunk library, or the token library, for the transformer.

**Nearest.** The next function is `nearest`. It accepts chunks and a library, computes the distances of those chunks to all the tokens in the library, and finds the closest one, the argmin of the distances. The idea is simple: it finds the token in the library that is most similar to each given chunk.

**Encode.** The next function is `encode`. It accepts a series and a library, and returns the token ids for that series. It turns the series into chunks, finds the nearest token for each chunk, and chains them. There is one detail here: each chunk is measured from the rebuilt curve so far, not from the true curve. So the next token corrects the error so far, instead of letting it pile up. And if the last piece of the series is shorter than a chunk, it is matched against the first points of each token, so the tokens always cover the whole series.

**Decode.** And `decode` is the other way around. It accepts a set of token ids and a start value, takes the shapes from the library, and chains them back into actual values, starting from the start value. Every token adds chunk size minus 1 points, so the result can be a bit longer than needed, and we cut it to the length we want.

So these are the functions that we need to implement the chunking. The next question is: what chunk size would be best for training the transformer later? So next, I start a new notebook, build libraries with different chunk sizes, analyse each size with respect to different metrics, and decide what is the best, the optimal chunk size for our design.

## 3. The chunk notebook

*(open `chunk.ipynb`)*

### 3.1 Settings: chunk sizes and library size (about 2 minutes)

*(cell 2, imports and settings)*

The first code cell in this notebook imports the required libraries and the functions from `chunking.py`. There are also two design parameters here.

The first is the chunk sizes. I decided to run different sizes, and I call them from very small to very large: XS, S, M, L, XL, XXL and XXXL. I start from XS equal to 2. That is the minimum size where a chunk is meaningful, because a chunk of size 1 is not really a chunk, it is just a point, and that is our current transformer. Then S is 4, M is 8, L is 10, XL is 14, XXL is 18, and XXXL is 24. So seven sizes, from 2 to 24 points.

Let me explain this with the context window. The context window for this prediction is 80 points. Each chunk shares one point with the next one, so a chunk moves the curve forward by size minus 1 points. A chunk size of 2 means about 79 tokens in the context window, a chunk size of 8 means 11 tokens, and a chunk size of 24 means only 3 tokens. These are the options I want to examine, to see how they model our degradation trajectories.

The second parameter is the vocabulary size, which is how many tokens I want to keep in the library, the size of my library. I choose 256, and that is the same for all chunk sizes.

### 3.2 Train and validation episodes (about 2 minutes)

*(cells 3 and 4)*

The next thing I do is load my data and divide it into a training set and a validation set. `load_benchmark_data` gives a dictionary with two data sets, one train and one test. I am not going to use the test data at all in this chunk design. In the next steps, we want to test and evaluate the forecasts on those test data, and using the test data for designing the chunks would be leakage in forecasting. So I only take the train data.

Then I split it with `train_test_split`, with 0.6. This gives 60% of the episodes to train and the other 40% to validation. The split is by whole episodes, so an episode never ends up partly in train and partly in validation. The result is 2,320 training episodes and 1,548 validation episodes.

Why do we need a validation set at all? The libraries are built from the training episodes, so the training episodes are not a fair test of the library. The validation episodes are episodes the library has never seen. If a library only works well on the episodes it was built from, we would not know that. So all the metrics that I use for the decision are computed on the validation set. And the test set stays untouched until the very end, when we compare the forecasts.

### 3.3 Building the libraries (about 2 minutes)

*(cells 5 and 6)*

Now I build the libraries, using the training episodes only. I start with an empty dictionary, `libraries`. Then I loop over the sizes: for each name and size, I cut the training episodes into chunks with `chunk_episodes`, and I fit a library with `fit_library` with 256 tokens, and store it under its name.

When I run it, we see, for example, that size 2 gives about 276,000 training chunks, size 8 gives about 39,000 training chunks, and size 24 gives about 11,600 training chunks, and each one becomes a library of 256 tokens. So the smaller the chunk, the more chunks we get from the same episodes.

And remember what each chunk looks like when it goes into k-means. It is not the raw values. It is the relative change, starting at 0. So two chunks that have the same shape, but one is at a low degradation level and the other is at a high level, end up close to each other, and they can share the same token. That is what I mean when I say the library learns shapes, not levels.

The k-means uses a fixed seed, 42, so if I run it again, I get the same library. So now we are done with building the libraries.

### 3.4 The metrics and the design bar (about 4 minutes)

*(cell 7, the design bar)*

Next is the decision: which of these libraries is better to model the degradation, and to use later for training a chunk-based transformer. The metrics I have in mind are the following.

The first one is accuracy. I want a library of chunks to be able to rebuild the degradation episodes. That means: if we take a degradation trajectory, encode it into tokens, and decode it back to actual values, how much error is there between the real episode and the rebuilt episode? I measure it with the rebuild mean absolute error. Here, I encode the true next 30 steps into tokens and decode them again. This is the best any model of this design could do. For scale, I compare it with a linear trend, a straight line through the last 20 context points.

The second metric is decreasing. From the degradation phenomena that we are modelling, we know that degradation should not decrease. A decreasing token goes against the accepted understanding in degradation modelling. A chunk can only be decreasing because of noise, so a decreasing token is a negative sign. For each library, I calculate the share of tokens that are decreasing.

The third metric is again about the mechanism of degradation. Degradation should not zigzag, meaning it should not degrade, then improve, then degrade again. That is also noise, and we treat zigzag as a negative sign. We quantify it by looking at the changes in the chunk, turning those changes into signs, and counting how often the sign changes. If the direction changes at least twice, the chunk is zigzag.

The fourth is coverage. By coverage, I mean: for the held-out validation set, how many of the library tokens are actually used to model the validation set? If some tokens never get used on new data, those tokens are not very useful, and that goes against the library. A library where many tokens never get used on new data has lost some of its ability to generalise, the common shapes across data sets. So coverage is the share of library tokens that are used for encoding an unseen data set.

And before I look at any result, I fix the bar. A design passes only if, on validation, all four hold: the rebuild MAE is at most half of the linear trend MAE; at most 10% of the tokens are decreasing; at most 10% of the tokens are zigzag; and at least half of the 256 tokens are used. I do not change the bar after I see the table.

There is one more column, tokens per context: how long the token sequence is for an 80-step context. Shorter means fewer rollout steps later. This is a trade-off, not a bar.

### 3.5 Computing the metrics (about 3 minutes)

*(cell 8)*

Now I write the code that, in a loop over the libraries, computes these metrics on the validation set.

The first function is `decreasing`. It gets a batch of chunks. Because our chunks all start from 0, this function is simple: we just look at the last value of a chunk, and if it is negative, the chunk is decreasing. An alternative would be to fit a straight line to all the points in the chunk and check if the slope is negative, which also accounts for the noise inside the chunk. But for our chunks, which are normalised by their starting point, I think the simple version works, so I go with it.

The next function is `zigzag`. It takes the changes inside each chunk, turns them into signs, takes the changes of those signs, and counts them. If there are two or more changes, the chunk is zigzag.

Then I divide the validation set into the context and the horizon, the true values. The first 80 points of each trajectory are the context, and the next 30 are the horizon. Then I apply the linear trend forecaster to the context, forecast over the horizon, and calculate the MAE of that forecast. That is the linear trend MAE.

Then I make an empty list of rows and fill it with the metrics of each library. For each library, I get the size. The future is the last context point plus the 30 true steps. The last context point is included because it is the starting point for the first chunk. The rebuild is the result of encoding the future with the library and decoding it back, cut to the 30 steps.

Then I collect, for each design: the name, the size, the rebuild MAE over all validation episodes, the linear trend MAE for comparison, the decreasing share of the library, the zigzag share of the library, and the tokens used on the validation chunks, as a share of the library size. I also add tokens per context. Finally, I put the rows into a pandas table, set the design as the index, and round to 3 decimals.

### 3.6 The results table (about 4 minutes)

*(run cell 8 and look at the table)*

This table is the main table, the one that contains all the information we need to decide which design is best. It shows the metrics for the different sizes, from XS to XXXL.

First, the rebuild MAE. It increases with the size of the chunks, and that is expected. Small chunks lose less when we regenerate the trajectory. Bigger chunks smooth out the trajectory, so the curve after encoding and decoding is not the same as the original. The error goes from 0.003 for size 2, to 0.041 for size 4, to 0.077 for size 8, and up to 0.128 for size 24. These are not percentages, they are just mean absolute errors. The linear trend has an error of 0.495, so compared to the linear trend, the rebuild error of all designs is very low, and all of them are acceptable on accuracy. We still set a threshold, half of the linear trend, about 0.25, to make sure we don't accept very large errors. Even size 24, with 0.128, is well below that, so all seven designs pass the accuracy bar. But if I want to be stricter and keep the rebuild error clearly low, the two largest sizes, 18 and 24, are the weakest, with 0.118 and 0.128.

In terms of decreasing share, we can see that small chunks have a higher decreasing share than larger chunks, and that is also expected. These degradation trajectories are noisy, but over time they tend to increase, not decrease. Over a larger chunk, we don't see a big share of decreasing chunks, but small chunks are very noisy and tend to decrease. About 29% of the tokens of size 2 are decreasing, about 22% for size 4, and it goes down to 9.4% for size 8, and further to 2% for size 24. So the decreasing share is an important metric for our design choice. If we accept at most 10% of tokens to be decreasing, we cannot accept XS and S, the sizes 2 and 4. From size 8 on, the decreasing share is below 10%.

Next, the zigzag share. It also tends to increase with the size, because of the noise. The more points we add to a chunk, the more zigzag shape we see, because there is more room for the direction to change. Size 2 cannot zigzag at all, because it has too few points, so it is at 0. From size 4, the zigzag share goes up: about 16% for size 4, about 50% for size 8, and 68% for size 24. So to be on the safe side, the smaller the chunk, the less zigzag it has. And here we already see a problem: from size 4 on, every design is above the 10% zigzag bar.

And it is the same for token coverage. The smaller the chunk size, the more of the tokens get used on the unseen data. Coverage goes from about 91% for size 2, to 83% for size 8, and down to 72% for size 24. All of them are well above half, so all designs pass coverage.

*(cell 9, the plot of decreasing and zigzag share against size)*

This plot shows the same thing: the decreasing share goes down as the chunk gets bigger, and the zigzag share goes up.

### 3.7 Reference: real chunks versus tokens (about 2 minutes)

*(cells 10 and 11)*

Before I decide, I want a reference. The zigzag bar fails most designs, so I want to know: how often are the real validation chunks decreasing or zigzag, and how often are the tokens that replace them? This shows how much of the zigzag is in the data itself.

For each design, I cut the validation episodes into real chunks, and I replace each real chunk by its nearest token. Then I measure decreasing and zigzag on both.

For size 8, about 68% of the real validation chunks are zigzag, but only about 15% of the tokens that replace them are zigzag. For size 4, it is about 22% real against about 7% for the tokens. And for size 24, about 85% of the real chunks zigzag, against about 27% of the replaced chunks. So the zigzag comes from the data: the real curves are noisy and wiggle up and down, and the longer the chunk, the more small wiggles it contains. The tokens actually smooth it, and zigzag much less than the real chunks.

For decreasing, at size 8, about 12% of the real chunks are decreasing, and about 10% of the replaced chunks. So for size 8, the tokens do not add decreasing compared to the real chunks, and the library itself, the 256 tokens, has 9.4% decreasing, which is what the bar checks.

### 3.8 Look at it: true curve and decoded curve (about 2 minutes)

*(cells 12 and 13, the plot)*

Now I look at it. This plot shows two validation episodes, the true curve in black, and the decoded curve for each design. The small sizes follow the true curve very closely, including the small noise. The bigger sizes, like 18 and 24, still follow the main trend, but they smooth out the small wiggles and the bends. The medium sizes, like 8, stay closer to the true curve. That fits what we saw in the numbers: the rebuild error grows with size, but size 8 stays close to the true curve.

This plot is useful because a table of averages can hide things. Here we see the whole episode, from the start to the end, and we can check if the decoded curve keeps the level right. Because the chunks are chained, and each one starts where the last one ended, a small error in one token could move the rest of the curve. In the encode function, each chunk is measured from the rebuilt curve so far, so the next token can correct that. And in the plot, we see that the decoded curves stay on the true level, they do not drift away.

### 3.9 Decision (about 3 minutes)

*(cell 14)*

So let me make the decision. No design passes all four bars, and I do not change the bar.

On accuracy, all seven designs pass. On coverage, all seven pass too. On decreasing, we eliminate XS and S, the sizes 2 and 4, because 29% and 22% of their tokens are decreasing. And on the rebuild error, the two largest sizes, XXL and XXXL, 18 and 24 points, are the weakest: 0.118 and 0.128. They pass the accuracy bar, but they smooth the curves the most, and we can see that in the plot. So I set them aside too.

So we are left with 8, 10 and 14: M, L and XL. All three pass accuracy, decreasing and coverage, and all three fail the zigzag bar. Now we look at the zigzag share and the coverage. Size 8 has a zigzag share of about 50%, size 10 about 54%, and size 14 about 56%. And the coverage is 83% for size 8, 77% for size 10, and 73% for size 14. Size 8 also has the lowest rebuild error of the three, 0.077, against 0.088 and 0.103.

So, here we can say that a chunk of size 8, the medium design, is acceptable. It has a rebuild MAE of 0.077, which is below our threshold. Its decreasing share is 9.4%. Its zigzag share is about 50%, which fails the zigzag bar. And it covers 83% of the tokens on the unseen data. It needs 11 tokens per context.

The zigzag bar is the hard one, but as the reference showed, the zigzag comes from the data, and the tokens zigzag less than the real chunks. For size 8, 68% of the real chunks zigzag, against about 15% of the replaced chunks.

So our choice is the medium design, a chunk size of 8, with 256 tokens. I carry it forward as the best trade-off, not as a full pass. What would change my mind: a design with fewer zigzag tokens that keeps the error low and the decreasing share low, for example a different library size or a smoother chunk.

### 3.10 Export (about 1.5 minutes)

*(cells 15 and 16)*

And then we save this. The export is a small cell. It takes the chosen library, here M, the 8-point library, makes the `models` folder, and saves the library, the chunk size, the vocabulary size and the seed with `np.savez`, to `models/chunker_8pts_K256.npz`. This file, the library, the chunk size and K, is the input for the next step: training a transformer on chunk tokens.

Saving the chunk size and K together with the library is useful, because later, the training code can load one file and know exactly which design it is using: how many points each token covers, and how many tokens there are. It does not need to guess, and it cannot mix a library with the wrong chunk size. And because the normalisation is fixed, the training code only needs the same functions from `chunking.py` to encode the episodes into tokens.

## 4. Summary and conclusion (about 2.5 minutes)

So, just to recap what we have done.

We looked into the issues with the current transformer, and we could see that the current transformer fails to forecast over a long horizon.

We looked at the functions that build our chunk library: normalise, chunk episodes, fit library, nearest, encode and decode. The key design decision there is that each chunk is stored as change relative to its start, and consecutive chunks share one point, so the tokens can be chained.

Then we built libraries for seven chunk sizes, from 2 to 24 points, with 256 tokens each, using only the training episodes. We compared them on validation with four metrics: rebuild accuracy, decreasing share, zigzag share, and coverage, against a bar that we fixed before seeing the results.

The small sizes rebuild very well, but many of their tokens are decreasing. As the chunk gets bigger, the decreasing share goes down, the rebuild error goes up, and the zigzag share goes up. We eliminated sizes 2 and 4 because of the decreasing share, and sizes 18 and 24 because of the rebuild error. That left 8, 10 and 14, and between those, size 8 had the lowest zigzag share, the best coverage and the lowest rebuild error. All designs from size 4 on fail the zigzag bar, but the reference showed that the real data zigzags even more than the tokens.

So we made our choice: the medium design, a chunk size of 8, with 256 tokens, as the best trade-off, and we saved its library for the next step.

One honest point: my zigzag bar of 10% was too strict for this noisy data, because even the real chunks zigzag much more than that. I keep the bar as it was set, and I say clearly that the chosen design does not meet it. The decision is a trade-off between accuracy, plausibility and coverage, and size 8 gives the best balance of these for the next step.

## 5. Epilogue (about 1 minute)

So this is the chunk design. We started from a transformer that predicts one point at a time and struggles over a long horizon, and we built a library of chunk shapes that can represent the degradation curves with a small error. We chose the medium design, the 8-point chunks, with 256 tokens, because it keeps the decreasing tokens under our bar, rebuilds the curves well, and has the best coverage and the lowest zigzag share among the sizes that were left.

This is not the end. The next step is to train a transformer on these chunk tokens, and compare its forecast with the baseline on the held-out test data, which we did not touch here. Thank you for watching.
