import numpy as np

from src.patch_tokenizer import PatchTokenizer, kmeans, normalize_windows, patch_offsets, sliding_windows


def test_patch_offsets_remove_level():
    windows = np.array([[1., 2, 3, 4, 10, 10, 11, 13]])
    offsets, anchors = patch_offsets(windows, 4)
    assert anchors.tolist() == [[1., 4.]]                     # own first point, then value before patch
    assert offsets.tolist() == [[[0, 1, 2, 3], [6, 6, 7, 9]]]
    # same shape at another level -> same offsets
    shifted, _ = patch_offsets(windows + 100, 4)
    assert np.allclose(shifted, offsets)


def test_chain_with_exact_codebook_rebuilds_curve():
    rng = np.random.default_rng(0)
    windows = np.cumsum(rng.normal(size=(5, 32)), axis=1)
    offsets, _ = patch_offsets(windows, 8)
    tok = PatchTokenizer(offsets.reshape(-1, 8))              # every patch is its own code
    ids = tok.encode(offsets)
    assert np.allclose(tok.chain(ids, windows[:, 0]), windows, atol=1e-5)
    assert np.allclose(tok.chain(ids[:, 1:], windows[:, 7]), windows[:, 8:], atol=1e-5)


def test_kmeans_recovers_separated_clusters():
    rng = np.random.default_rng(1)
    truth = np.array([[0, 0], [10, 0], [0, 10]], dtype=float)
    x = np.concatenate([c + rng.normal(scale=0.1, size=(200, 2)) for c in truth])
    centers = kmeans(x, 3, n_iter=10, seed=0)
    assert np.abs(np.sort(centers, axis=0) - np.sort(truth, axis=0)).max() < 0.1


def test_fit_encode_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    episodes = np.cumsum(rng.random((20, 40)), axis=1)
    norm, _ = normalize_windows(sliding_windows(episodes, 32), context_window=24)
    offsets, _ = patch_offsets(norm, 8)
    tok = PatchTokenizer.fit(offsets, vocab_size=16, n_iter=5)
    assert tok.vocab_size == 16 and tok.patch_len == 8
    ids = tok.encode(offsets)
    assert ids.shape == offsets.shape[:2] and ids.max() < 16
    tok.save(tmp_path / "tok.npz")
    assert np.array_equal(PatchTokenizer.load(tmp_path / "tok.npz").encode(offsets), ids)
