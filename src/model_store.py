"""
Load trained models, from a local path or from a Weights & Biases model artifact.

A saved model is a set of files next to each other (written by Learner.save_model):

    <name>.safetensors        weights
    <name>_config.json        DegradationTransformer constructor arguments
    <name>_digitizer.json     UniformDigitizer settings   (or _digitizer.npz for a QuantileDigitizer)
    <name>_tokenizer.npz      PatchTokenizer codebook      (PatchTransformer models, instead of a digitizer)

Every training run with WandBCallback uploads these files as a new version of the
"rollout-transformer" (or "patch-transformer") model artifact (v0, v1, ...), aliased with
the run name; the newest version is also aliased "latest".
"""
import json
from pathlib import Path

from .model import DegradationTransformer
from .preprocessing import QuantileDigitizer, UniformDigitizer

DEFAULT_ARTIFACT = "rollout-transformer"
DEFAULT_DOWNLOAD_ROOT = Path("models/wandb")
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
    """Load a model saved by Learner.save_model or PatchLearner.save_model.

    Returns (model, digitizer) for a DegradationTransformer and (model, tokenizer) for a
    PatchTransformer. The digitizer / tokenizer is rebuilt from the saved files, so it always
    matches the model's vocabulary, whatever the calling notebook is set to.
    """
    from safetensors.torch import load_model

    model_path = Path(model_path)
    config = json.loads(companion_path(model_path, "_config.json").read_text())
    if config.pop("model_class", None) == "PatchTransformer":
        from .patch_model import PatchTransformer
        from .patch_tokenizer import PatchTokenizer

        config.pop("context_window_points", None)
        model = PatchTransformer(**config)
        load_model(model, str(model_path))
        model.eval()
        return model, PatchTokenizer.load(str(companion_path(model_path, "_tokenizer.npz")))
    model = DegradationTransformer(**config)
    load_model(model, str(model_path))
    model.eval()
    return model, load_digitizer(model_path, config["vocab_size"])


def download_wandb_model(ref, project, entity=None, root=DEFAULT_DOWNLOAD_ROOT, artifact=DEFAULT_ARTIFACT):
    """Download a model artifact from W&B and return the path of its .safetensors file.

    ref: "rollout-transformer:v1", "rollout-transformer:latest", "rollout-transformer:<run name>",
         or just the part after the colon ("v1", "latest", "<run name>") of `artifact`
         (default "rollout-transformer"; "patch-transformer" for patch models).
    Files go to <root>/<artifact>-<version>/ (models/ is git-ignored); an already
    downloaded version is reused after W&B verifies its checksums.

    If a W&B run is active, the artifact is registered as that run's input, so the W&B
    lineage graph shows which model an evaluation run scored.
    """
    import wandb

    if ":" not in ref:
        ref = f"{artifact}:{ref}"
    if "/" not in ref:
        entity = entity or (wandb.run.entity if wandb.run is not None else wandb.Api().default_entity)
        ref = f"{entity}/{project}/{ref}"
    found = wandb.run.use_artifact(ref, type="model") if wandb.run is not None else wandb.Api().artifact(ref, type="model")
    directory = Path(root) / f"{found.name.split(':')[0]}-{found.version}"
    found.download(root=str(directory))
    weights = sorted(directory.glob("*.safetensors"))
    if len(weights) != 1:
        raise FileNotFoundError(f"expected one .safetensors file in artifact {ref}, found {[w.name for w in weights]}")
    return weights[0]
