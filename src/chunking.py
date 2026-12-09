"""
Chunk tokens: cut a degradation curve into short overlapping chunks, remove
level and scale from each, and cluster them into a library of shapes.

Consecutive chunks share one point (the last value of one chunk is the first
value of the next), so tokens can be chained back into a curve starting from
the last known value.
"""
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

FLOOR = 0.5  # never divide by a first value smaller than this


def normalize(chunks, start, floor=FLOOR):
    """Change relative to the start value: (x - x0) / x0, so every chunk starts at 0."""
    return (chunks - start[:, None]) / np.maximum(start, floor)[:, None]


def chunk_episodes(episodes, size, floor=FLOOR):
    """(n_episodes, length) -> (n_chunks, size), chunks overlapping by one point."""
    windows = np.lib.stride_tricks.sliding_window_view(episodes, size, axis=1)[:, ::size - 1]
    chunks = windows.reshape(-1, size)
    return normalize(chunks, chunks[:, 0], floor)


def fit_library(chunks, k, seed=42):
    """k-means on the chunks; the k cluster centres are the tokens, shape (k, size)."""
    return KMeans(n_clusters=k, n_init=1, random_state=seed).fit(chunks).cluster_centers_


def nearest(chunks, library):
    """Id of the closest token for each chunk."""
    distances = (chunks ** 2).sum(1)[:, None] - 2 * chunks @ library.T + (library ** 2).sum(1)[None]
    return distances.argmin(1)


def encode(series, library, floor=FLOOR):
    """
    Token ids (n, n_chunks) for series (n, length), first point = known start.

    Each chunk is measured from the rebuilt curve so far, not the true one, so
    the next token corrects the error so far instead of letting it pile up.
    """
    step = library.shape[1] - 1
    start = series[:, 0].astype(np.float64)
    ids = []
    for i in range(0, series.shape[1] - step, step):
        token = nearest(normalize(series[:, i:i + step + 1], start, floor), library)
        ids.append(token)
        start = start + library[token, -1] * np.maximum(start, floor)
    return np.stack(ids, axis=1)


def decode(ids, start, library, floor=FLOOR):
    """Chain tokens into a curve from the start values; returns the points after start."""
    start = np.asarray(start, dtype=np.float64)
    pieces = []
    for token in ids.T:
        chunk = start[:, None] + library[token] * np.maximum(start, floor)[:, None]
        pieces.append(chunk[:, 1:])
        start = chunk[:, -1]
    return np.concatenate(pieces, axis=1)


class Chunker:
    """
    A chunk library together with the settings it was built with, in one object.

    Fit it on training episodes, then encode and decode curves. Save it to one
    file and load it later, for example in a training loop.

    Normalisation is fixed: every chunk is its change relative to its own start
    value, (x - x0) / max(x0, floor), so the library learns shapes, not levels.
    """

    NORMALISATION = "relative change"

    def __init__(self, chunk_len, k=128, seed=42, floor=FLOOR):
        self.chunk_len = int(chunk_len)  # points per chunk
        self.k = int(k)                  # number of tokens
        self.seed = int(seed)
        self.floor = float(floor)
        self.library = None              # (k, chunk_len) once fitted

    def fit(self, train_episodes):
        """Build the library from training episodes only."""
        chunks = chunk_episodes(train_episodes, self.chunk_len, self.floor)
        self.library = fit_library(chunks, self.k, self.seed)
        return self

    def encode(self, curves):
        """Token ids (n, n_chunks) for curves (n, length); the first point is the known start."""
        return encode(curves, self._fitted_library(), self.floor)

    def decode(self, ids, start):
        """Curves (n, n_chunks * (chunk_len - 1)) from token ids and start values."""
        return decode(ids, start, self._fitted_library(), self.floor)

    def save(self, path):
        """One .npz file: the library and its settings."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, library=self._fitted_library(), chunk_len=self.chunk_len, k=self.k,
                 seed=self.seed, floor=self.floor, normalisation=self.NORMALISATION)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        assert str(data["normalisation"]) == cls.NORMALISATION, "file uses a different normalisation"
        chunker = cls(int(data["chunk_len"]), int(data["k"]), int(data["seed"]), float(data["floor"]))
        chunker.library = data["library"]
        return chunker

    def _fitted_library(self):
        if self.library is None:
            raise ValueError("fit the chunker first")
        return self.library
