"""
Save and load trained models.

A saved model is a set of files next to each other (written by Learner.save_model):

    <name>.safetensors        weights
    <name>_config.json        DegradationTransformer constructor arguments
    <name>_digitizer.json     UniformDigitizer settings   (or _digitizer.npz for a QuantileDigitizer)
"""
import json
from pathlib import Path

from .model import DegradationTransformer
from .preprocessing import QuantileDigitizer, UniformDigitizer

# Range every UniformDigitizer in this repo has used; applies to models saved before
# the digitizer settings were stored next to the weights.
LEGACY_DIGITIZER_RANGE = (0.0, 1.3)


def companion_path(model_path, suffix):
    """models/x.safetensors -> models/x<suffix>"""
    return Path(str(model_path).replace(".safetensors", suffix))


def save_digitizer(digitizer, model_path):
    if isinstance(digitizer, QuantileDigitizer):
        digitizer.save(str(companion_path(model_path, "_digitizer.npz")))
    elif isinstance(digitizer, UniformDigitizer):
        settings = {"vocab_size": digitizer.vocab_size, "min_val": digitizer.min_val, "max_val": digitizer.max_val}
        companion_path(model_path, "_digitizer.json").write_text(json.dumps(settings))


def load_digitizer(model_path, vocab_size):
    npz = companion_path(model_path, "_digitizer.npz")
    if npz.exists():
        return QuantileDigitizer.load(str(npz))
    settings = companion_path(model_path, "_digitizer.json")
    if settings.exists():
        return UniformDigitizer(**json.loads(settings.read_text()))
    min_val, max_val = LEGACY_DIGITIZER_RANGE
    return UniformDigitizer(vocab_size=vocab_size, min_val=min_val, max_val=max_val)


def load_trained_model(model_path):
    """Load a model saved by Learner.save_model. Returns (model, digitizer).

    The digitizer is rebuilt from the saved files, so it always matches the model's
    vocabulary, whatever VOCAB_SIZE the calling notebook is set to.
    """
    from safetensors.torch import load_model

    model_path = Path(model_path)
    config = json.loads(companion_path(model_path, "_config.json").read_text())
    model = DegradationTransformer(**config)
    load_model(model, str(model_path))
    model.eval()
    return model, load_digitizer(model_path, config["vocab_size"])
