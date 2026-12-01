import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

wandb = pytest.importorskip("wandb")

from src.benchmark import LastValueForecaster
from src.evaluation import forecast_metrics
from src.callbacks import WandBCallback, log_benchmark_to_wandb, log_figure_to_wandb
from src.learner import Learner
from src.losses import DistanceWeightedCELoss
from src.model import DegradationTransformer
from src.preprocessing import VariableContextTimeSeriesDataset


def test_wandb_callback_offline_run(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    rng = np.random.default_rng(0)
    episodes = np.cumsum(rng.random((6, 20)), axis=1).astype(np.float32)
    dataset = VariableContextTimeSeriesDataset(episodes, max_context_window=8, min_context_window=4, vocab_size=32)
    loader = DataLoader(dataset, batch_size=8)
    model = DegradationTransformer(vocab_size=32, context_window=8, embedding_dim=16, num_heads=4, num_blocks=1,
                                   metadata_dim=7, use_padding=True, min_context_window=4)
    model_path = tmp_path / "models" / "m.safetensors"
    cb = WandBCallback(config={"BATCH_SIZE": 8}, model_path=model_path, log_every=2)
    learner = Learner(model, torch.optim.Adam(model.parameters()), DistanceWeightedCELoss(20, vocab_size=32),
                      loader, loader, cbs=[cb], device="cpu")
    learner.fit(1, eval_every=5)

    run = cb.run
    try:
        assert run.config["BATCH_SIZE"] == 8
        assert run.config["model/n_params"] > 0
        assert "git/commit" in run.config
        assert run.summary["final/step"] == learner.step
        assert model_path.exists() and model_path.with_name("m_config.json").exists()

        results = {"toy": {"last value": forecast_metrics(LastValueForecaster(), episodes, horizon=3, context_window=8)}}
        log_benchmark_to_wandb(results)
        assert "benchmark/toy/last value/mae" in run.summary.keys()
        import matplotlib.pyplot as plt
        plt.plot([0, 1])
        log_figure_to_wandb("figures/test")
        plt.close("all")
    finally:
        run.finish()
