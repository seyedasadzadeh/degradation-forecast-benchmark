import importlib.util
import json
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_training_corpus.py"
spec = importlib.util.spec_from_file_location("build_training_corpus", SCRIPT_PATH)
build_training_corpus_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_training_corpus_module)


def test_build_training_corpus_synthetic_only(tmp_path):
    output = tmp_path / "episodes.npy"
    metadata_output = tmp_path / "metadata.json"
    diagnostics_output = tmp_path / "diagnostics.json"

    episodes, metadata, diagnostics = build_training_corpus_module.build_training_corpus(
        n_synthetic=12,
        episode_length=40,
        seed=5,
        output_path=output,
        metadata_path=metadata_output,
        diagnostics_path=diagnostics_output,
        context_window=10,
        future_window=5,
    )

    assert episodes.shape == (12, 40)
    assert len(metadata) == 12
    assert diagnostics["included_sources"] == ["synthetic"]
    assert diagnostics["window_budget"]["total_windows"] == 312
    assert np.load(output).shape == (12, 40)
    assert len(json.loads(metadata_output.read_text(encoding="utf-8"))) == 12
    assert json.loads(diagnostics_output.read_text(encoding="utf-8"))["overall_shape"]["n_episodes"] == 12

