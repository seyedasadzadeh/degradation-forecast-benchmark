
import numpy as np
import json
import torch

from src.evaluation import forecast_metrics
from src.learner import Learner
from src.model import DegradationTransformer
from src.preprocessing import TimeSeriesDataset
from src.preprocessing import VariableContextTimeSeriesDataset
from src.preprocessing import WindowNormalizer
from src.preprocessing import UniformDigitizer
from src.preprocessing import context_metadata

from safetensors.torch import load_model


def test_normalizer_2d():
    normalizer = WindowNormalizer()
    window = np.array([[1, 2, 3], [4, 5, 6]])
    normalized, params = normalizer.normalize(window)
    assert np.allclose(normalized[...,-1], 1), "normalization is not correct"
    assert np.allclose(normalized[...,0], 0), "normalization is not correct"
    denormalized = normalizer.denormalize(normalized, params)
    assert np.allclose(window, denormalized), "Denormalization did not return the original window"
    
    
def test_normalizer_1d():
    normalizer = WindowNormalizer()
    window = np.array([1, 2, 3])
    normalized, params = normalizer.normalize(window)
    assert np.allclose(normalized[...,-1], 1), "normalization is not correct"
    assert np.allclose(normalized[...,0], 0), "normalization is not correct"
    denormalized = normalizer.denormalize(normalized, params)
    assert np.allclose(window, denormalized), "Denormalization did not return the original window"
    denormalized_0 = normalizer.denormalize(normalized[0], params)
    assert np.allclose(window[0], denormalized_0), "Denormalization did not return the original element"


def test_saved_model_reloads_and_predicts_identically(tmp_path):
    torch.manual_seed(0)
    model = DegradationTransformer(
        vocab_size=32,
        context_window=8,
        embedding_dim=16,
        num_heads=4,
        num_blocks=1,
        metadata_dim=7,
        use_padding=True,
        min_context_window=3,
    )
    learner = Learner(model, optim=None, loss_func=None, train_loader=None, test_loader=None, cbs=[], device="cpu")
    weights_path = tmp_path / "models" / "model.safetensors"
    learner.save_model(weights_path)

    with open(tmp_path / "models" / "model_config.json", "rb") as f:
        model_params = json.load(f)
    reloaded = DegradationTransformer(**model_params)
    load_model(reloaded, str(weights_path))
    reloaded_learner = Learner(reloaded, optim=None, loss_func=None, train_loader=None, test_loader=None, cbs=[], device="cpu")

    x_batch = np.linspace(0, 1, 2 * 10, dtype=np.float32).reshape(2, 10)
    y_predict = learner.predict(x_batch, num_periods=30)
    assert y_predict.shape == (2, 30)
    assert np.array_equal(y_predict, reloaded_learner.predict(x_batch, num_periods=30))


def test_context_metadata_values():
    window = np.array([[1, 2, 4, 7], [3, 3, 3, 3]], dtype=np.float32)
    metadata = context_metadata(window)
    expected_first = np.array([1, 7, 6, 7, 2, np.std([1, 2, 3])], dtype=np.float32)
    expected_second = np.array([3, 3, 0, 3, 0, 0], dtype=np.float32)
    assert metadata.shape == (2, 6)
    assert np.allclose(metadata[0], expected_first)
    assert np.allclose(metadata[1], expected_second)


def test_context_metadata_can_include_context_length_fraction():
    window = np.array([[1, 2, 4, 7]], dtype=np.float32)
    metadata = context_metadata(window, context_length=4, max_context_window=10)
    assert metadata.shape == (1, 7)
    assert np.isclose(metadata[0, -1], 0.4)


def test_dataset_returns_metadata_and_conditioned_model_predicts():
    data = np.stack([
        np.linspace(0, 1, 20),
        np.linspace(2, 5, 20),
    ]).astype(np.float32)
    dataset = TimeSeriesDataset(data, context_window=8, vocab_size=32)
    x_tokens, metadata, y_token = dataset[0]
    assert x_tokens.shape == (8,)
    assert metadata.shape == (6,)
    assert y_token.shape == ()

    model = DegradationTransformer(
        vocab_size=32,
        context_window=8,
        embedding_dim=16,
        num_heads=4,
        num_blocks=1,
        metadata_dim=6,
    )
    learner = Learner(model, optim=None, loss_func=None, train_loader=None, test_loader=None, cbs=[], device="cpu")
    y_predict = learner.predict(data[:, :8], num_periods=3, temperature=0.0)
    assert y_predict.shape == (2, 3)


def test_predict_returns_only_generated_steps_for_longer_context():
    model = DegradationTransformer(
        vocab_size=32,
        context_window=4,
        embedding_dim=16,
        num_heads=4,
        num_blocks=1,
        metadata_dim=6,
    )
    learner = Learner(model, optim=None, loss_func=None, train_loader=None, test_loader=None, cbs=[], device="cpu")
    x = np.array([[0, 1, 2, 3, 4, 5]], dtype=np.float32)

    y_predict = learner.predict(x, num_periods=3, temperature=0.0)

    assert y_predict.shape == (1, 3)


def test_predict_default_temperature_is_deterministic():
    torch.manual_seed(0)
    model = DegradationTransformer(
        vocab_size=32,
        context_window=4,
        embedding_dim=16,
        num_heads=4,
        num_blocks=1,
        metadata_dim=6,
    )
    learner = Learner(model, optim=None, loss_func=None, train_loader=None, test_loader=None, cbs=[], device="cpu")
    x = np.array([[0, 1, 2, 3]], dtype=np.float32)

    y_predict_a = learner.predict(x, num_periods=4)
    y_predict_b = learner.predict(x, num_periods=4)

    assert np.array_equal(y_predict_a, y_predict_b)


def test_variable_context_dataset_left_pads_and_masks():
    data = np.arange(20, dtype=np.float32)[None, :]
    dataset = VariableContextTimeSeriesDataset(
        data,
        max_context_window=8,
        min_context_window=3,
        vocab_size=16,
        preferred_context_windows=[3],
        seed=1,
    )

    x_tokens, metadata, attention_mask, y_token = dataset[0]

    assert x_tokens.shape == (8,)
    assert metadata.shape == (7,)
    assert attention_mask.shape == (8,)
    assert y_token.shape == ()
    assert np.all(x_tokens[:5].numpy() == 16)
    assert np.all(attention_mask[:5].numpy() == 0)
    assert np.all(attention_mask[-3:].numpy() == 1)
    assert np.isclose(metadata[-1].item(), 3 / 8)


def test_padding_model_uses_input_only_pad_token_and_mask():
    model = DegradationTransformer(
        vocab_size=16,
        context_window=8,
        embedding_dim=16,
        num_heads=4,
        num_blocks=1,
        metadata_dim=7,
        use_padding=True,
        min_context_window=3,
    )
    x = np.array([[16, 16, 16, 16, 16, 1, 2, 3]], dtype=np.int64)
    mask = np.array([[0, 0, 0, 0, 0, 1, 1, 1]], dtype=np.float32)
    metadata = np.zeros((1, 7), dtype=np.float32)

    logits = model(
        torch.tensor(x, dtype=torch.long),
        torch.tensor(metadata, dtype=torch.float32),
        attention_mask=torch.tensor(mask, dtype=torch.float32),
    )

    assert model.tpembed.token_embed.num_embeddings == 17
    assert logits.shape == (1, 16)


def test_learner_trains_and_predicts_with_variable_context_padding():
    data = np.stack([
        np.linspace(0, 1, 20),
        np.linspace(1, 3, 20),
    ]).astype(np.float32)
    dataset = VariableContextTimeSeriesDataset(
        data,
        max_context_window=8,
        min_context_window=3,
        vocab_size=16,
        seed=2,
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=4)
    model = DegradationTransformer(
        vocab_size=16,
        context_window=8,
        embedding_dim=16,
        num_heads=4,
        num_blocks=1,
        metadata_dim=7,
        use_padding=True,
        min_context_window=3,
    )
    learner = Learner(
        model,
        optim=torch.optim.Adam(model.parameters(), lr=1e-3),
        loss_func=torch.nn.CrossEntropyLoss(),
        train_loader=loader,
        test_loader=loader,
        cbs=[],
        device="cpu",
    )
    x_batch, metadata_batch, attention_mask, y_batch = next(iter(loader))
    loss = learner.train_one_batch(x_batch, y_batch, metadata_batch, attention_mask)
    y_predict = learner.predict(data[:, :3], num_periods=2, temperature=0.0)

    assert loss.item() > 0
    assert y_predict.shape == (2, 2)


def test_padding_model_enforces_min_context_window():
    model = DegradationTransformer(
        vocab_size=16,
        context_window=8,
        embedding_dim=16,
        num_heads=4,
        num_blocks=1,
        metadata_dim=7,
        use_padding=True,
        min_context_window=3,
    )
    learner = Learner(model, optim=None, loss_func=None, train_loader=None, test_loader=None, cbs=[], device="cpu")
    x = np.array([[0, 1]], dtype=np.float32)

    try:
        learner.predict(x, num_periods=1, temperature=0.0)
    except ValueError as e:
        assert "shorter than the model minimum" in str(e)
    else:
        raise AssertionError("Expected a ValueError for too-short context.")


def test_forecast_metrics_uses_sliding_windows_and_reports_errors():
    class ZeroForecaster:
        def forecast(self, context, horizon):
            return np.zeros((context.shape[0], horizon), dtype=np.float32)

    data = np.array([
        [0, 1, 2, 3, 4],
        [1, 2, 3, 4, 5],
    ], dtype=np.float32)

    metrics = forecast_metrics(
        ZeroForecaster(),
        data,
        horizon=2,
        context_window=2,
        batch_size=2,
        return_predictions=True,
    )

    y_true = np.array([
        [2, 3],
        [3, 4],
        [3, 4],
        [4, 5],
    ], dtype=np.float32)
    assert metrics["n_samples"] == 4
    assert metrics["x_context"].shape == (4, 2)
    assert metrics["y_true"].shape == (4, 2)
    assert metrics["y_pred"].shape == (4, 2)
    assert np.allclose(metrics["y_true"], y_true)
    assert np.isclose(metrics["mae"], np.mean(np.abs(y_true)))
    assert np.isclose(metrics["mse"], np.mean(y_true ** 2))
    assert np.isclose(metrics["final_mae"], np.mean(np.abs(y_true[:, -1])))
    assert metrics["per_horizon_mae"].shape == (2,)
    assert metrics["per_horizon_mse"].shape == (2,)


def test_learner_forecast_is_median_rollout():
    torch.manual_seed(0)
    model = DegradationTransformer(vocab_size=32, context_window=4, embedding_dim=16, num_heads=4, num_blocks=1, metadata_dim=6)
    learner = Learner(model, optim=None, loss_func=None, train_loader=None, test_loader=None, cbs=[], device="cpu")
    x = np.array([[0, 1, 2, 3], [3, 2, 2, 1]], dtype=np.float32)
    assert np.array_equal(learner.forecast(x, 5), learner.predict(x, num_periods=5, decoding="median", temperature=0.0))


def test_uniform_digitizer_round_trip():
    digitizer = UniformDigitizer(vocab_size=1000, min_val=0, max_val=1.3)
    tokens = np.arange(1000)
    centres = digitizer.de_digitize_np(tokens)
    # every bin centre maps back to its own token
    assert np.array_equal(digitizer.digitize_np(centres), tokens)
    # decoding error is at most half a bin
    values = np.random.default_rng(0).uniform(0, 1.3, 10_000)
    assert np.abs(digitizer.de_digitize_np(digitizer.digitize_np(values)) - values).max() <= digitizer.bin_width / 2 + 1e-9
    # torch and numpy decoders agree
    assert np.allclose(digitizer.de_digitize_torch(torch.tensor(tokens)).numpy(), centres, atol=1e-6)


class _FixedLogitsModel(torch.nn.Module):
    """Always returns the same next-token logits; for testing decoding rules."""

    def __init__(self, probs):
        super().__init__()
        self.vocab_size = len(probs)
        self.context_window = 4
        self.metadata_dim = 0
        self.register_buffer("logits", torch.log(torch.tensor(probs, dtype=torch.float32)))

    def forward(self, x, metadata=None, attention_mask=None):
        return self.logits.expand(x.shape[0], -1)


def test_median_decoding_ignores_single_spike():
    # 40% spike on token 2, 60% spread evenly over tokens 6..9: argmax picks 2, median picks 6 (CDF: 0.40 up to token 5, 0.55 at token 6)
    probs = np.full(10, 1e-6)
    probs[2] = 0.4
    probs[6:10] = 0.15
    probs = probs / probs.sum()
    digitizer = UniformDigitizer(vocab_size=10, min_val=0, max_val=1.3)
    learner = Learner(_FixedLogitsModel(probs), optim=None, loss_func=None, train_loader=None,
                      test_loader=None, cbs=[], device="cpu", digitizer=digitizer)
    x = np.array([[0.0, 0.5, 0.8, 1.0]], dtype=np.float32)  # normalized window = itself
    argmax = learner.predict(x, num_periods=1, decoding="argmax")
    median = learner.predict(x, num_periods=1, decoding="median")
    assert np.isclose(argmax[0, 0], digitizer.de_digitize_np(2), atol=1e-5)
    assert np.isclose(median[0, 0], digitizer.de_digitize_np(6), atol=1e-5)


def test_predict_rejects_unknown_decoding():
    model = DegradationTransformer(vocab_size=32, context_window=4, embedding_dim=16, num_heads=4, num_blocks=1, metadata_dim=6)
    learner = Learner(model, optim=None, loss_func=None, train_loader=None, test_loader=None, cbs=[], device="cpu")
    try:
        learner.predict(np.zeros((1, 4), dtype=np.float32), num_periods=1, decoding="mean")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
