"""
Version the benchmark data with Weights & Biases.

Two dataset artifacts:
  degradation-corpus  synthetic training corpus (degradation_episodes.npy + metadata, diagnostics)
  real-episodes       real evaluation episodes (real_degradation_episodes.csv + metadata, diagnostics)

Every version gets the alias "sha-<first 12 hex chars of the episodes file SHA-256>", so a
run can find the exact artifact matching the file it loaded from disk and record it as an
input (W&B lineage: data -> training run -> model).
"""
import hashlib
from pathlib import Path

CORPUS_ARTIFACT = "degradation-corpus"
PRETRAINING_ARTIFACT = "pretraining-corpus"
REAL_ARTIFACT = "real-episodes"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_alias(sha256):
    return f"sha-{sha256[:12]}"


def log_dataset_artifact(artifact_name, files, project, sha_path=None, description="",
                         artifact_metadata=None, aliases=(), job_type="build-dataset"):
    """Upload `files` as a new version of a W&B dataset artifact. Returns the artifact.

    The version is aliased "latest", "sha-<12 hex>" of `sha_path` (default: the first
    file) and any extra `aliases`.
    """
    import wandb

    sha = sha256_file(sha_path or files[0])
    metadata = {"sha256": sha, **(artifact_metadata or {})}
    with wandb.init(project=project, job_type=job_type, config=metadata) as run:
        artifact = wandb.Artifact(artifact_name, type="dataset", description=description, metadata=metadata)
        for path in files:
            artifact.add_file(str(path), name=Path(path).name)
        run.log_artifact(artifact, aliases=["latest", sha_alias(sha), *aliases])
        artifact.wait()
    return artifact


def use_dataset_artifact(run, artifact_name, path, project, rebuild_hint=""):
    """Record the dataset artifact version matching the local file `path` as an input of `run`.

    Returns the file's SHA-256. If no uploaded version matches the file (e.g. a locally
    rebuilt dataset that was never uploaded), prints a warning and records only the hash.
    """
    sha = sha256_file(path)
    try:
        run.use_artifact(f"{run.entity}/{project}/{artifact_name}:{sha_alias(sha)}", type="dataset")
    except Exception as exc:  # wandb raises CommError / ValueError depending on version
        print(f"warning: could not link {path} (sha {sha[:12]}) to a '{artifact_name}' artifact: "
              f"{type(exc).__name__}: {exc}. If this file was never uploaded, {rebuild_hint or 'upload it'}. "
              f"The hash is still recorded in the run config.")
    return sha


def log_corpus_artifact(episodes_path, metadata_path, diagnostics_path, project, description="",
                        artifact_metadata=None, aliases=(), artifact_name=CORPUS_ARTIFACT):
    """Upload a synthetic corpus as a new version of the "degradation-corpus" artifact (or
    `artifact_name`, e.g. "pretraining-corpus")."""
    return log_dataset_artifact(artifact_name, [episodes_path, metadata_path, diagnostics_path], project,
                                description=description, artifact_metadata=artifact_metadata,
                                aliases=aliases, job_type="build-corpus")


def use_corpus_artifact(run, episodes_path, project, artifact_name=CORPUS_ARTIFACT):
    return use_dataset_artifact(run, artifact_name, episodes_path, project,
                                rebuild_hint="rebuild it with scripts/build_training_corpus.py --wandb")


def log_real_artifact(episodes_path, files, project, description="", artifact_metadata=None, aliases=()):
    """Upload the real evaluation episodes as a new version of the "real-episodes" artifact."""
    return log_dataset_artifact(REAL_ARTIFACT, [episodes_path, *files], project, description=description,
                                artifact_metadata=artifact_metadata, aliases=aliases, job_type="build-real")


def use_real_artifact(run, episodes_path, project):
    return use_dataset_artifact(run, REAL_ARTIFACT, episodes_path, project,
                                rebuild_hint="rebuild it with scripts/build_real_episodes.py --wandb")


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
        "end_of_life_fraction": build.get("end_of_life_fraction", 0.0),
    }


def real_data_info(episodes_path, diagnostics_path):
    """SHA-256 and build version of the real episodes on disk (version 1 = pre-versioning data)."""
    import json

    build = {}
    if Path(diagnostics_path).exists():
        build = json.loads(Path(diagnostics_path).read_text())
    return {
        "sha256": sha256_file(episodes_path),
        "version": build.get("real_data_version", 1),
        "counts": build.get("counts", {}),
    }
