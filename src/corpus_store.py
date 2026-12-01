"""
Version the training corpus with Weights & Biases.

The corpus (degradation_episodes.npy + its metadata and diagnostics) is uploaded as a
"degradation-corpus" dataset artifact. Every version gets the alias "sha-<first 12 hex chars
of the .npy SHA-256>", so a training run can find the exact artifact matching the file it
loaded from disk and record it as an input (W&B lineage: corpus -> training run -> model).
"""
import hashlib
from pathlib import Path

CORPUS_ARTIFACT = "degradation-corpus"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_alias(sha256):
    return f"sha-{sha256[:12]}"


def log_corpus_artifact(episodes_path, metadata_path, diagnostics_path, project, description="",
                        artifact_metadata=None, aliases=()):
    """Upload the corpus files as a new version of the dataset artifact. Returns the artifact."""
    import wandb

    sha = sha256_file(episodes_path)
    with wandb.init(project=project, job_type="build-corpus", config={"corpus_sha256": sha, **(artifact_metadata or {})}) as run:
        artifact = wandb.Artifact(CORPUS_ARTIFACT, type="dataset", description=description,
                                  metadata={"sha256": sha, **(artifact_metadata or {})})
        for path in (episodes_path, metadata_path, diagnostics_path):
            artifact.add_file(str(path), name=Path(path).name)
        run.log_artifact(artifact, aliases=["latest", sha_alias(sha), *aliases])
        artifact.wait()
    return artifact


def use_corpus_artifact(run, episodes_path, project):
    """Record the corpus artifact matching the local file as an input of `run`.

    Returns the file's SHA-256. If no uploaded version matches the file (e.g. a locally
    rebuilt corpus that was never uploaded), prints a warning and records only the hash.
    """
    sha = sha256_file(episodes_path)
    try:
        run.use_artifact(f"{run.entity}/{project}/{CORPUS_ARTIFACT}:{sha_alias(sha)}", type="dataset")
    except Exception as exc:  # wandb raises CommError / ValueError depending on version
        print(f"warning: could not link {episodes_path} (sha {sha[:12]}) to a '{CORPUS_ARTIFACT}' artifact: "
              f"{type(exc).__name__}: {exc}. If this corpus was never uploaded, rebuild it with "
              f"scripts/build_training_corpus.py --wandb. The hash is still recorded in the run config.")
    return sha


def corpus_info(episodes_path, diagnostics_path):
    """SHA-256 and generator settings of the corpus on disk (generator_version 1 = pre-versioning corpus)."""
    import json

    build = {}
    if Path(diagnostics_path).exists():
        build = json.loads(Path(diagnostics_path).read_text()).get("build_config", {})
    return {
        "sha256": sha256_file(episodes_path),
        "generator_version": build.get("generator_version", 1),
        "include_random_shocks": build.get("include_random_shocks", True),
    }
