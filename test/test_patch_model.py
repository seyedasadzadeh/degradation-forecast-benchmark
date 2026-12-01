import numpy as np
import torch
import torch.nn.functional as F

from src.losses import ShapeAwareCELoss
from src.model_store import load_trained_model
from src.patch_learner import IGNORE_INDEX, PatchLearner, PatchWindowDataset
from src.patch_model import PatchTransformer
from src.patch_tokenizer import PatchTokenizer, normalize_windows, patch_offsets, sliding_windows


def _tokenizer(patch_len=8, vocab_size=16, seed=0):
    rng = np.random.default_rng(seed)
    episodes = np.cumsum(rng.random((30, 120)), axis=1)
    norm, _ = normalize_windows(sliding_windows(episodes, 112), 80)
    offsets, _ = patch_offsets(norm, patch_len)
    return PatchTokenizer.fit(offsets, vocab_size=vocab_size, n_iter=3), episodes


def test_model_is_causal():
    torch.manual_seed(0)
    model = PatchTransformer(vocab_size=16, max_patches=6, embedding_dim=32, num_heads=4, num_blocks=2).eval()
    tokens = torch.randint(0, 16, (2, 6))
    levels = torch.rand(2, 6, 2)
    out = model(tokens, levels)
    tokens2, levels2 = tokens.clone(), levels.clone()
    tokens2[:, 4:] = (tokens2[:, 4:] + 1) % 16
    levels2[:, 4:] += 1
    out2 = model(tokens2, levels2)
    assert out.shape == (2, 6, 16)
    assert torch.allclose(out[:, :4], out2[:, :4], atol=1e-6)   # earlier positions never see later patches
    assert not torch.allclose(out[:, 4:], out2[:, 4:])


def test_dataset_targets_are_next_tokens():
    tok, episodes = _tokenizer()
    ds = PatchWindowDataset(episodes, tok)
    tokens, levels, targets = ds[0]
    assert ds.n_patches == 14 and len(ds) == 30 * 9
    assert torch.equal(targets[:-1], tokens[1:]) and targets[-1] == IGNORE_INDEX
    assert levels.shape == (14, 2)
    assert torch.allclose(levels[1:, 0], levels[:-1, 1], atol=1e-5)  # each patch starts where the last ended


def test_shape_aware_loss():
    codebook = np.array([[0.0, 0.0], [0.01, 0.01], [1.0, 1.0]])
    logits = torch.randn(5, 3)
    targets = torch.tensor([0, 1, 2, 0, -100])
    one_hot = ShapeAwareCELoss(codebook, true_mass=1.0)
    assert torch.allclose(one_hot(logits, targets), F.cross_entropy(logits, targets, ignore_index=-100))
    soft = ShapeAwareCELoss(codebook, true_mass=0.5)
    mass = soft.true_token_mass()
    # the true shape keeps at least true_mass (more where the temperature cap binds, as in this tiny book)
    assert (mass >= 0.5 - 1e-3).all()
    assert soft.soft_targets[0, 1] > 0.2 and soft.soft_targets[0, 2] < 1e-3   # shared with the near shape only
    assert mass[2] > 0.99                                                       # isolated shape keeps its target


def test_forecast_and_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    tok, episodes = _tokenizer()
    model = PatchTransformer(tok.vocab_size, max_patches=14, embedding_dim=32, num_heads=4, num_blocks=1)
    learner = PatchLearner(model, None, None, None, None, cbs=[], tokenizer=tok, device="cpu")
    context = episodes[:3, :80]
    forecast = learner.forecast(context, 30)
    assert forecast.shape == (3, 30) and np.isfinite(forecast).all()
    for decoding in PatchLearner.DECODINGS:
        assert learner.predict(context, 4, decoding=decoding).shape == (3, 32)

    path = tmp_path / "patch.safetensors"
    learner.save_model(path)
    model2, tok2 = load_trained_model(path)
    assert isinstance(model2, PatchTransformer) and np.array_equal(tok2.codebook, tok.codebook)
    reloaded = PatchLearner(model2, None, None, None, None, cbs=[], tokenizer=tok2, device="cpu")
    assert np.allclose(reloaded.forecast(context, 30), forecast)


def test_rollout_continues_from_last_context_value():
    # a codebook with only a flat shape: the forecast must stay exactly at the last value
    tok = PatchTokenizer(np.zeros((1, 8)))
    model = PatchTransformer(1, max_patches=14, embedding_dim=16, num_heads=2, num_blocks=1)
    learner = PatchLearner(model, None, None, None, None, cbs=[], tokenizer=tok, device="cpu")
    context = np.linspace(0, 5, 80)[None]
    assert np.allclose(learner.forecast(context, 30), 5.0)
