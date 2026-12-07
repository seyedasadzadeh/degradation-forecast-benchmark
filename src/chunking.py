"""
Chunk tokens: cut a degradation curve into short overlapping chunks, remove
level and scale from each, and cluster them into a library of shapes.

Consecutive chunks share one point (the last value of one chunk is the first
value of the next), so tokens can be chained back into a curve starting from
the last known value.
"""
import numpy as np
from sklearn.cluster import KMeans

FLOOR = 0.5  # never divide by a first value smaller than this


def normalize(chunks, start):
    """Change relative to the start value: (x - x0) / x0, so every chunk starts at 0."""
    return (chunks - start[:, None]) / np.maximum(start, FLOOR)[:, None]


def chunk_episodes(episodes, size):
    """(n_episodes, length) -> (n_chunks, size), chunks overlapping by one point."""
    windows = np.lib.stride_tricks.sliding_window_view(episodes, size, axis=1)[:, ::size - 1]
    chunks = windows.reshape(-1, size)
    return normalize(chunks, chunks[:, 0])


def fit_library(chunks, k, seed=42):
    """k-means on the chunks; the k cluster centres are the tokens, shape (k, size)."""
    return KMeans(n_clusters=k, n_init=1, random_state=seed).fit(chunks).cluster_centers_


def nearest(chunks, library):
    """Id of the closest token for each chunk."""
    distances = (chunks ** 2).sum(1)[:, None] - 2 * chunks @ library.T + (library ** 2).sum(1)[None]
    return distances.argmin(1)


def encode(series, library):
    """
    Token ids (n, n_chunks) for series (n, length), first point = known start.

    Each chunk is measured from the rebuilt curve so far, not the true one, so
    the next token corrects the error so far instead of letting it pile up.
    """
    step = library.shape[1] - 1
    start = series[:, 0].astype(np.float64)
    ids = []
    for i in range(0, series.shape[1] - step, step):
        token = nearest(normalize(series[:, i:i + step + 1], start), library)
        ids.append(token)
        start = start + library[token, -1] * np.maximum(start, FLOOR)
    return np.stack(ids, axis=1)


def decode(ids, start, library):
    """Chain tokens into a curve from the start values; returns the points after start."""
    start = np.asarray(start, dtype=np.float64)
    pieces = []
    for token in ids.T:
        chunk = start[:, None] + library[token] * np.maximum(start, FLOOR)[:, None]
        pieces.append(chunk[:, 1:])
        start = chunk[:, -1]
    return np.concatenate(pieces, axis=1)
