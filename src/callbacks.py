import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from .preprocessing import QuantileDigitizer

class Callback:
    def __init__(self): pass
    def before_fit(self, learner): pass
    def before_train_batch(self, learner): pass
    def before_test_batch(self, learner): pass
    def before_epoch(self, learner): pass
    def after_train_batch(self, learner): pass
    def after_test_batch(self, learner): pass
    def after_epoch(self, learner): pass
    def after_validate(self, learner): pass
    def after_fit(self, learner): pass

class LogitDistributionCallback(Callback):
    def __init__(self, sample_freq=1):
        self.sample_freq = sample_freq  # How often to plot (every N epochs)
    
    def after_epoch(self, learner):
        if learner.epoch % self.sample_freq == 0:
            # Get a test batch
            batch = next(iter(learner.test_loader))
            x_batch, metadata_batch, attention_mask, y_batch = learner._unpack_supervised_batch(batch)
            # Move batch to device and get model predictions (logits)
            x_batch = x_batch.to(learner.device)
            if metadata_batch is not None:
                metadata_batch = metadata_batch.to(learner.device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(learner.device)
            y_batch = y_batch.to(learner.device)
            with torch.no_grad():
                y_predict = learner.model(x_batch, metadata_batch, attention_mask=attention_mask)
            # For a few samples, plot logits around the target
            probs = torch.softmax(y_predict, dim=-1)
            probs_cpu = probs.cpu().numpy()
            y_cpu = y_batch.cpu().numpy()
            for i in range(probs_cpu.shape[0]):
                plt.plot(range(probs_cpu.shape[1]), probs_cpu[i])
                plt.bar(int(y_cpu[i]), 1, color='red', width=2)
                plt.show()

def plot_loss_history(learner, ax=None):
    """Train and test loss on one axis, both against the training step.

    Faint line: loss of every training batch. Solid lines: mean training loss
    over each evaluation interval and the test loss at that step (learner.history).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    steps = np.arange(1, len(learner.train_losses) + 1)
    ax.plot(steps, learner.train_losses, color="tab:blue", alpha=0.2, lw=0.8, label="train (per batch)")
    history = getattr(learner, "history", [])
    if history:
        h_steps = [h["step"] for h in history]
        ax.plot(h_steps, [h["train_loss"] for h in history], "o-", color="tab:blue", label="train (interval mean)")
        ax.plot(h_steps, [h["test_loss"] for h in history], "o-", color="tab:orange", label="test")
    ax.set_xlabel("training step (batch)")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


class ProgressCallback(Callback):
    """Live train/test loss plot in a notebook; the final plot stays in the output."""
    def __init__(self, update_freq=50):
        self.update_freq = update_freq

    def after_train_batch(self, learner):
        if learner.step % self.update_freq == 0:
            self._update_plot(learner)

    def after_validate(self, learner):
        self._update_plot(learner)

    def _update_plot(self, learner):
        from IPython.display import clear_output
        clear_output(wait=True)
        plot_loss_history(learner)
        plt.show()
        if learner.history:
            h = learner.history[-1]
            print(f"last eval: epoch {h['epoch']}  step {h['step']}: train {h['train_loss']:.4f}  test {h['test_loss']:.4f}")

    def after_fit(self, learner):
        self._update_plot(learner)

class SaveModel(Callback):
    def __init__(self, file_name="degradation_transformer_model.safetensors"):
        self.file_name = file_name
    def after_fit(self, learner):
        # saves weights, config, and digitizer bins (if QuantileDigitizer)
        learner.save_model(self.file_name)

class WandBCallback(Callback):
    """Track a training run in Weights & Biases.

    Logs, against the global training step:
      * train/loss          mean training loss over the last `log_every` batches
      * train/lr            learning rate
      * valid/loss          loss on the validation loader at every Learner.validate()
      * train/interval_loss mean training loss since the previous validation
    and, once per run:
      * config: everything passed in `config`, plus model architecture, optimizer,
        parameter count, loader sizes, git commit and whether the tree was dirty
        (the uncommitted diff is uploaded as git_diff.patch)
      * the trained model (weights + config, saved to `model_path`) as a versioned
        W&B model artifact

    The run is left open after fit (unless finish_on_fit=True) so benchmark results
    can be attached to the same run with `log_benchmark_to_wandb` and figures with
    `log_figure_to_wandb`; close it with `wandb.finish()`.
    If a W&B run is already active, the callback logs into it instead of starting one.
    """

    def __init__(self, project="degradation-forecast-benchmark", config=None, name=None, tags=None,
                 notes=None, model_path=None, artifact_name="rollout-transformer", log_every=50,
                 finish_on_fit=False, **init_kwargs):
        self.project = project
        self.config = dict(config or {})
        self.name = name
        self.tags = list(tags or [])
        self.notes = notes
        self.model_path = model_path
        self.artifact_name = artifact_name
        self.log_every = int(log_every)
        self.finish_on_fit = finish_on_fit
        self.init_kwargs = init_kwargs
        self.run = None

    def before_fit(self, learner):
        import wandb
        self.run = wandb.run or wandb.init(project=self.project, name=self.name, tags=self.tags,
                                           notes=self.notes, job_type="train", **self.init_kwargs)
        model = learner.model
        auto_config = {
            "model/class": type(model).__name__,
            "model/n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model/vocab_size": getattr(model, "vocab_size", None),
            "model/context_window": getattr(model, "context_window", None),
            "model/metadata_dim": getattr(model, "metadata_dim", None),
            "model/use_padding": getattr(model, "use_padding", None),
            "model/min_context_window": getattr(model, "min_context_window", None),
            "num_epochs": learner.num_epochs,
            "device": str(learner.device),
            "loss": repr(learner.loss_func),
            "digitizer": repr(learner.digitizer),
            "train_batches_per_epoch": len(learner.train_loader),
            "valid_batches": len(learner.test_loader),
            **_git_info(),
        }
        if learner.optim is not None:
            auto_config["optimizer"] = type(learner.optim).__name__
            auto_config["optimizer/defaults"] = {k: v for k, v in learner.optim.defaults.items()
                                                 if isinstance(v, (int, float, str, bool, tuple))}
        self.run.config.update({**auto_config, **self.config}, allow_val_change=True)
        if auto_config.get("git/dirty"):
            _upload_git_diff(self.run)
        self.run.define_metric("step")
        for prefix in ("train/*", "valid/*"):
            self.run.define_metric(prefix, step_metric="step")
        self.run.define_metric("valid/loss", step_metric="step", summary="min")
        self._recent = []

    def after_train_batch(self, learner):
        self._recent.append(learner.last_train_loss)
        if learner.step % self.log_every == 0:
            self.run.log({
                "step": learner.step,
                "train/loss": float(np.mean(self._recent)),
                "train/lr": learner.optim.param_groups[0]["lr"] if learner.optim is not None else None,
                "train/epoch": learner.epoch + (learner.train_idx + 1) / len(learner.train_loader),
            })
            self._recent = []

    def after_validate(self, learner):
        h = learner.history[-1]
        self.run.log({"step": h["step"], "valid/loss": h["test_loss"], "train/interval_loss": h["train_loss"]})

    def after_fit(self, learner):
        import wandb
        if self.model_path is not None:
            from pathlib import Path
            path = Path(self.model_path)
            learner.save_model(str(path))  # make sure the uploaded files are from this run
            final = learner.history[-1] if learner.history else {}
            artifact = wandb.Artifact(self.artifact_name, type="model", metadata={
                "final_step": final.get("step"), "final_valid_loss": final.get("test_loss"),
                "model_path": str(path), **{k: v for k, v in self.run.config.items() if k.startswith("model/")},
            })
            for suffix in (".safetensors", "_config.json", "_digitizer.json", "_digitizer.npz", "_tokenizer.npz"):
                f = Path(str(path).replace(".safetensors", suffix))
                if f.exists():
                    artifact.add_file(str(f))
            self.run.log_artifact(artifact, aliases=["latest", self.run.name or self.run.id])
        if learner.history:
            self.run.summary["final/valid_loss"] = learner.history[-1]["test_loss"]
            self.run.summary["final/step"] = learner.history[-1]["step"]
        if self.finish_on_fit:
            self.run.finish()


def _git_info():
    """Commit hash, branch and dirty flag of the repo this process runs in ({} outside git)."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {
            "git/commit": git("rev-parse", "HEAD"),
            "git/branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "git/dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {}


def _upload_git_diff(run):
    """Save the uncommitted diff (tracked files, notebooks excluded) with the run."""
    import subprocess
    try:
        diff = subprocess.run(["git", "diff", "HEAD", "--", ".", ":(exclude)*.ipynb"],
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return
    path = os.path.join(run.dir, "git_diff.patch")
    with open(path, "w") as f:
        f.write(diff)
    run.save(path, base_path=run.dir, policy="now")


def log_benchmark_to_wandb(results, prefix="benchmark", run=None):
    """Attach `benchmark.compare` results to the active W&B run.

    Logs a table (one row per dataset x model with every scalar metric), puts each
    scalar into the run summary as `<prefix>/<dataset>/<model>/<metric>` so runs can be
    compared in the W&B runs table, and logs per-horizon MAE as line plots.
    """
    import wandb
    run = run or wandb.run
    if run is None:
        return
    rows, columns = [], None
    for data_name, by_model in results.items():
        for model_name, m in by_model.items():
            scalars = {k: float(v) for k, v in m.items() if np.ndim(v) == 0}
            columns = columns or ["dataset", "model", *scalars]
            rows.append([data_name, model_name, *[scalars.get(c) for c in columns[2:]]])
            for k, v in scalars.items():
                run.summary[f"{prefix}/{data_name}/{model_name}/{k}"] = v
    run.log({f"{prefix}/table": wandb.Table(columns=columns, data=rows)})
    for data_name, by_model in results.items():
        names = list(by_model)
        curves = [list(map(float, by_model[n]["per_horizon_mae"])) for n in names]
        run.log({f"{prefix}/{data_name}/per_horizon_mae": wandb.plot.line_series(
            xs=list(range(1, len(curves[0]) + 1)), ys=curves, keys=names,
            title=f"{data_name}: MAE by forecast step", xname="steps ahead")})


def log_figure_to_wandb(name, fig=None, run=None):
    """Log a matplotlib figure (default: the current one) as an image to the active W&B run."""
    import wandb
    run = run or wandb.run
    if run is None:
        return
    run.log({name: wandb.Image(fig if fig is not None else plt.gcf())})


class MLflowCallback(Callback):
    def __init__(self, update_freq=50):
        self.update_freq = update_freq
        self.train_losses = []
        self.test_losses = []

    def before_fit(self, learner):
        import mlflow
        mlflow.start_run()
        mlflow.log_params({
                       'vocab_size': learner.model.vocab_size,
                        'context_window': learner.model.context_window,
                        'embedding_dim': learner.model.tpembed.token_embed.embedding_dim,
                        'num_heads': learner.model.tbls_list[0].mha.num_heads,
                        'num_blocks': len(learner.model.tbls_list),
                        "learning_rate": learner.optim.param_groups[0]['lr'],
                        "epochs": learner.num_epochs
                        }
                    )
        mlflow.log_metric("train_size", len(learner.train_loader))
        mlflow.log_metric("test_size", len(learner.test_loader))


    def after_train_batch(self, learner):
        import mlflow
        if learner.train_idx % self.update_freq == 0:
            self.train_losses = list(learner.train_losses)
            mlflow.log_metric("train_loss", self.train_losses[-1], step=learner.train_idx)

    def after_test_batch(self, learner):
        import mlflow
        if learner.test_idx % self.update_freq == 0:
            self.test_losses = list(learner.test_losses)
            mlflow.log_metric("test_loss", self.test_losses[-1], step=learner.test_idx)
            

    def after_epoch(self, learner):
        import mlflow
        mlflow.log_metric("last_test_loss", sum(self.test_losses[-50:]) / len(self.test_losses[-50:]), 
                      step=learner.epoch)
    
    def after_fit(self, learner):
        import mlflow
        import mlflow.pytorch
        import torch

        # Put model in eval mode
        learner.model.eval()
        
        # Get device from model
        device = next(learner.model.parameters()).device
        
        # Create example token input.
        example_input = torch.randint(
            0,
            learner.model.vocab_size,
            (1, learner.model.context_window),
            device=device
        )
        
        # Generate example output (forward pass, no grad)
        with torch.no_grad():
            example_output = learner.model(example_input)
        
        # Convert to numpy for MLflow
        example_input_np = example_input.cpu().numpy()
        example_output_np = example_output.cpu().numpy()

        # Start MLflow run (if not already active)
        if not mlflow.active_run():
            mlflow.start_run()

        # Log model with both input and output examples
        mlflow.pytorch.log_model(
            pytorch_model=learner.model,
            artifact_path="model",
            input_example=example_input_np,
            #output_example=example_output_np  # This is critical!
        )

        mlflow.end_run()
