"""
Patch tokenizer: a learned vocabulary of curve shapes.

A window is scaled with the same min-max normalization the model uses (context -> about
0-1), then cut into patches of `patch_len` points. Each patch is represented by its
*offsets*: every point minus the value just before the patch (for the first patch of a
window, minus its own first point). The offsets carry the patch's shape (rate, curvature,
noise) but not its level, so the same shape gets the same token at any level.

The codebook is learned once from the training corpus by k-means over these offset
vectors and then frozen, like an LLM tokenizer's vocabulary. Encoding maps a patch to the
id of its nearest codebook shape; decoding returns that shape, and a curve is rebuilt by
chaining shapes: each patch starts where the previous one ended.

    tok = PatchTokenizer.fit(train_offsets, vocab_size=1024)
    ids = tok.encode(offsets)                 # (n, patch_len) -> (n,)
    curve = tok.chain(ids, start_value)       # ids -> points, anchored at start_value
"""
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Patches
# ---------------------------------------------------------------------------
MIN_SPAN = 0.5  # benchmark units (0-15 scale)


def normalize_windows(windows, context_window, min_span=MIN_SPAN):
    """Min-max scale each window by its first `context_window` points (as the model does).

    The context range is floored at `min_span`: a (nearly) flat context would otherwise be
    divided by almost zero, blowing its noise up to the full 0-1 range and any later
    movement up to huge offsets. With the floor a flat context stays flat. About 8% of the
    synthetic training windows have a context range below 0.5; no real window does.

    Returns (normalized windows, (mins, spans)) so results can be mapped back to the
    original scale with value * span + min.
    """
    windows = np.asarray(windows, dtype=np.float64)
    context = windows[:, :context_window]
    mins = context.min(axis=1, keepdims=True)
    spans = np.maximum(context.max(axis=1, keepdims=True) - mins, min_span)
    return (windows - mins) / spans, (mins, spans)


def patch_offsets(windows, patch_len):
    """Cut windows into patches and remove each patch's level.

    windows: (n, length) with length divisible by patch_len.
    Returns offsets (n, n_patches, patch_len) and anchors (n, n_patches): patch values are
    anchor + offsets. The anchor is the value just before the patch, or the patch's own first
    point for the first patch.
    """
    windows = np.asarray(windows, dtype=np.float64)
    n, length = windows.shape
    if length % patch_len:
        raise ValueError(f"window length {length} is not a multiple of patch_len {patch_len}.")
    patches = windows.reshape(n, length // patch_len, patch_len)
    anchors = np.concatenate([windows[:, :1], windows[:, patch_len - 1:-1:patch_len]], axis=1)
    return patches - anchors[:, :, None], anchors


def sliding_windows(episodes, length, stride=1):
    """All windows of `length` points from every episode, (n_windows, length)."""
    episodes = np.asarray(episodes, dtype=np.float64)
    starts = range(0, episodes.shape[1] - length + 1, stride)
    return np.concatenate([episodes[:, s:s + length] for s in starts], axis=0)


# ---------------------------------------------------------------------------
# k-means
# ---------------------------------------------------------------------------
def _nearest(x, centers, max_entries=2 ** 26):
    """Index of and squared distance to the nearest center for every row of x."""
    chunk = max(1, max_entries // len(centers))  # bounds the (chunk, k) distance matrix
    c_sq = (centers ** 2).sum(axis=1)
    idx = np.empty(len(x), dtype=np.int64)
    dist = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), chunk):
        block = x[start:start + chunk]
        d = (block ** 2).sum(axis=1, keepdims=True) - 2 * block @ centers.T + c_sq
        idx[start:start + chunk] = d.argmin(axis=1)
        dist[start:start + chunk] = np.maximum(d[np.arange(len(block)), idx[start:start + chunk]], 0)
    return idx, dist


def kmeans(x, k, n_iter=30, seed=0, init_sample=50_000):
    """Lloyd's k-means with k-means++ initialization; empty clusters are re-seeded at the
    worst-fitted points. Returns centers (k, dim)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float32)
    sample = x[rng.choice(len(x), size=min(init_sample, len(x)), replace=False)]

    centers = np.empty((k, x.shape[1]), dtype=np.float32)
    centers[0] = sample[rng.integers(len(sample))]
    closest = ((sample - centers[0]) ** 2).sum(axis=1)
    for i in range(1, k):
        centers[i] = sample[rng.choice(len(sample), p=closest / closest.sum())]
        closest = np.minimum(closest, ((sample - centers[i]) ** 2).sum(axis=1))

    for _ in range(n_iter):
        idx, dist = _nearest(x, centers)
        counts = np.bincount(idx, minlength=k)
        sums = np.zeros_like(centers, dtype=np.float64)
        np.add.at(sums, idx, x)
        nonempty = counts > 0
        centers[nonempty] = (sums[nonempty] / counts[nonempty, None]).astype(np.float32)
        empty = np.flatnonzero(~nonempty)
        if len(empty):
            centers[empty] = x[np.argsort(dist)[-len(empty):]]
    return centers


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
class PatchTokenizer:
    def __init__(self, codebook):
        self.codebook = np.asarray(codebook, dtype=np.float32)  # (vocab_size, patch_len)

    @property
    def vocab_size(self):
        return self.codebook.shape[0]

    @property
    def patch_len(self):
        return self.codebook.shape[1]

    @classmethod
    def fit(cls, offsets, vocab_size=1024, n_iter=30, seed=0):
        """Learn the codebook from patch offsets, shape (..., patch_len)."""
        offsets = np.asarray(offsets).reshape(-1, np.shape(offsets)[-1])
        return cls(kmeans(offsets, vocab_size, n_iter=n_iter, seed=seed))

    def encode(self, offsets):
        """Patch offsets (..., patch_len) -> token ids (...)."""
        offsets = np.asarray(offsets, dtype=np.float32)
        idx, _ = _nearest(offsets.reshape(-1, self.patch_len), self.codebook)
        return idx.reshape(offsets.shape[:-1])

    def decode(self, ids):
        """Token ids (...) -> patch offsets (..., patch_len)."""
        return self.codebook[np.asarray(ids)]

    def chain(self, ids, start_value):
        """Rebuild a curve from consecutive token ids.

        ids: (n, n_patches); start_value: (n,), the value just before the first patch.
        Each patch is placed at the end of the previous one, so reconstruction errors
        accumulate along the chain, exactly as they would in a rollout.
        Returns (n, n_patches * patch_len).
        """
        shapes = self.decode(ids).astype(np.float64)                 # (n, p, L)
        ends = np.cumsum(shapes[:, :, -1], axis=1)                    # level change after each patch
        starts = np.concatenate([np.zeros((len(ends), 1)), ends[:, :-1]], axis=1)
        curve = np.asarray(start_value, dtype=np.float64)[:, None, None] + starts[:, :, None] + shapes
        return curve.reshape(len(curve), -1)

    def save(self, path):
        np.savez(path, codebook=self.codebook)

    @classmethod
    def load(cls, path):
        return cls(np.load(path)["codebook"])

    def __repr__(self):
        return f"PatchTokenizer(vocab_size={self.vocab_size}, patch_len={self.patch_len})"
