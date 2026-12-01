import json

import numpy as np

from src.learner import Learner
from src.model import DegradationTransformer
from src.model_store import load_trained_model
from src.preprocessing import UniformDigitizer


def _learner(vocab_size, digitizer):
    model = DegradationTransformer(vocab_size=vocab_size, context_window=8, embedding_dim=16, num_heads=4,
                                   num_blocks=1, metadata_dim=6)
    return Learner(model, None, None, None, None, cbs=[], device="cpu", digitizer=digitizer)


def test_saved_model_reloads_with_its_own_digitizer(tmp_path):
    path = tmp_path / "m.safetensors"
    learner = _learner(64, UniformDigitizer(vocab_size=64, min_val=0.0, max_val=1.5))
    learner.save_model(str(path))

    model, digitizer = load_trained_model(path)

    assert repr(digitizer) == "UniformDigitizer(vocab_size=64, min_val=0.0, max_val=1.5)"
    x = np.cumsum(np.ones((2, 8), dtype=np.float32), axis=1)
    reloaded = Learner(model, None, None, None, None, cbs=[], device="cpu", digitizer=digitizer)
    assert np.allclose(reloaded.forecast(x, 3), learner.forecast(x, 3))


def test_legacy_model_without_digitizer_file_uses_model_vocab(tmp_path):
    path = tmp_path / "m.safetensors"
    _learner(48, UniformDigitizer(vocab_size=48)).save_model(str(path))
    (tmp_path / "m_digitizer.json").unlink()

    model, digitizer = load_trained_model(path)

    assert json.loads((tmp_path / "m_config.json").read_text())["vocab_size"] == 48
    assert (digitizer.vocab_size, digitizer.min_val, digitizer.max_val) == (48, 0.0, 1.3)
