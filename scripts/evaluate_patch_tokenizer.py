#!/usr/bin/env python3
"""
Fit patch tokenizers (codebooks of curve shapes) on the synthetic training split and check
how well they represent synthetic and real curves, before any model is trained on them.

For every (patch_len, vocab_size):
  * patch error   - one patch encoded and decoded, placed at its true starting point
  * oracle MAE    - the TRUE next 30 steps tokenized, decoded and chained from the last
                    context value: the best any model predicting these tokens could do
                    (benchmark 0-15 scale, same windows as the linear-trend reference)
  * codebook use  - share of codes used on the test data and usage perplexity / vocab size

Writes codebooks, results.csv and figures to artifacts/checks/patch_tokenizer/ (git-ignored).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmark import CONTEXT_WINDOW, HORIZON, LinearTrendForecaster, load_benchmark_data, real_episodes_by_source
from src.patch_tokenizer import PatchTokenizer, normalize_windows, patch_offsets, sliding_windows

OUT = Path("artifacts/checks/patch_tokenizer")


def future_patches(patch_len):
    return -(-HORIZON // patch_len)


def prepare(episodes, patch_len):
    """Benchmark-style windows (80-point context + whole future patches), normalized like the model."""
    length = CONTEXT_WINDOW + future_patches(patch_len) * patch_len
    raw = sliding_windows(episodes, length)
    norm, (mins, spans) = normalize_windows(raw, CONTEXT_WINDOW)
    offsets, anchors = patch_offsets(norm, patch_len)
    return raw, norm, offsets, anchors, spans[:, 0]


def evaluate(tok, episodes, linear_mae_cache, name):
    p = tok.patch_len
    raw, norm, offsets, anchors, spans = prepare(episodes, p)
    ids = tok.encode(offsets)
    n_ctx = CONTEXT_WINDOW // p

    patch_err = np.abs(tok.decode(ids) - offsets)                                   # normalized units
    patch_mae = float((patch_err * spans[:, None, None]).mean())                      # benchmark units

    future = tok.chain(ids[:, n_ctx:], norm[:, CONTEXT_WINDOW - 1])[:, :HORIZON]
    oracle = future * spans[:, None] + raw[:, :CONTEXT_WINDOW].min(axis=1, keepdims=True)  # back to 0-15 scale
    truth = raw[:, CONTEXT_WINDOW:CONTEXT_WINDOW + HORIZON]
    oracle_err = np.abs(oracle - truth)

    if (name, p) not in linear_mae_cache:
        lin = LinearTrendForecaster(20).forecast(raw[:, :CONTEXT_WINDOW], HORIZON)
        linear_mae_cache[(name, p)] = float(np.abs(lin - truth).mean())

    counts = np.bincount(ids.ravel(), minlength=tok.vocab_size)
    prob = counts[counts > 0] / counts.sum()
    return {
        "dataset": name, "patch_len": p, "vocab_size": tok.vocab_size, "windows": len(raw),
        "patch_mae": patch_mae, "oracle_mae": float(oracle_err.mean()),
        "oracle_final_mae": float(oracle_err[:, -1].mean()), "linear_trend_mae": linear_mae_cache[(name, p)],
        "codes_used": float((counts > 0).mean()), "perplexity_ratio": float(np.exp(-(prob * np.log(prob)).sum()) / tok.vocab_size),
    }


def plot_gallery(tok, train_offsets, path, n=64):
    import matplotlib.pyplot as plt
    counts = np.bincount(tok.encode(train_offsets).ravel(), minlength=tok.vocab_size)
    order = np.argsort(-counts)
    picks = np.concatenate([order[:n // 2], order[np.linspace(n // 2, tok.vocab_size - 1, n // 2).astype(int)]])
    fig, axes = plt.subplots(8, n // 8, figsize=(2 * n // 8, 13), sharex=True)
    for ax, code in zip(axes.ravel(), picks):
        ax.plot(np.arange(1, tok.patch_len + 1), tok.codebook[code], "o-", ms=3)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(f"#{code} ({100 * counts[code] / counts.sum():.2f}%)", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle(f"{tok}: top: 32 most used shapes; bottom: 32 shapes spread over the usage ranking\n"
                 "(offset from the value before the patch, window-normalized units)")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def plot_oracle_examples(tok, eval_sets, path, per_set=2, seed=0):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    p, n_ctx = tok.patch_len, CONTEXT_WINDOW // tok.patch_len
    fig, axes = plt.subplots(len(eval_sets), per_set, figsize=(7 * per_set, 3 * len(eval_sets)), squeeze=False)
    for row, (name, episodes) in enumerate(eval_sets.items()):
        raw, norm, offsets, anchors, spans = prepare(episodes, p)
        ids = tok.encode(offsets)
        recon_ctx = tok.chain(ids[:, :n_ctx], norm[:, 0])            # context rebuilt from tokens only
        future = tok.chain(ids[:, n_ctx:], norm[:, CONTEXT_WINDOW - 1])
        mins = raw[:, :CONTEXT_WINDOW].min(axis=1)
        for col, i in enumerate(rng.choice(len(raw), per_set, replace=False)):
            ax = axes[row, col]
            ax.plot(raw[i], "k-", lw=1, label="truth")
            ax.plot(np.arange(CONTEXT_WINDOW), recon_ctx[i] * spans[i] + mins[i], "C0-", lw=1, alpha=0.8,
                    label="context from tokens (chained from start)")
            ax.plot(np.arange(CONTEXT_WINDOW, raw.shape[1]), future[i] * spans[i] + mins[i], "C3-", lw=1.5,
                    label="oracle future (true tokens, chained)")
            ax.axvline(CONTEXT_WINDOW - 0.5, color="grey", lw=0.5)
            ax.set_title(f"{name} window {i}", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patch-lens", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--n-iter", type=int, default=30)
    parser.add_argument("--gallery", default="8,1024", help="patch_len,vocab_size to plot")
    args = parser.parse_args(argv)

    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_benchmark_data()
    eval_sets = {"synthetic test": data["test"], **{f"real/{k}": v for k, v in real_episodes_by_source(data["real"]).items()}}

    rows, linear_cache = [], {}
    for p in args.patch_lens:
        _, _, train_offsets, _, _ = prepare(data["train"], p)
        for k in args.vocab_sizes:
            t0 = time.time()
            tok = PatchTokenizer.fit(train_offsets, vocab_size=k, n_iter=args.n_iter)
            tok.save(OUT / f"patch{p}_k{k}.npz")
            print(f"fit patch_len={p} vocab={k} on {train_offsets.size // p:,} patches in {time.time() - t0:.0f}s", flush=True)
            rows += [evaluate(tok, episodes, linear_cache, name) for name, episodes in eval_sets.items()]
            if f"{p},{k}" == args.gallery:
                plot_gallery(tok, train_offsets, OUT / f"gallery_patch{p}_k{k}.png")
                plot_oracle_examples(tok, eval_sets, OUT / f"oracle_examples_patch{p}_k{k}.png")

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "results.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.set_index(["dataset", "patch_len", "vocab_size"]).round(3).to_string())


if __name__ == "__main__":
    main()
