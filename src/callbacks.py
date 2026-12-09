import numpy as np
import torch
import matplotlib.pyplot as plt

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

def plot_loss_history(learner, ax=None, eval_name="test"):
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
        ax.plot(h_steps, [h["test_loss"] for h in history], "o-", color="tab:orange", label=eval_name)
        # the first batches have a huge loss (>50): zoom in on the range of the evaluated losses
        values = [h["train_loss"] for h in history] + [h["test_loss"] for h in history]
        ax.set_ylim(min(values) - 0.2, max(values) + 0.2)
    ax.set_xlabel("training step (batch)")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


class ProgressCallback(Callback):
    """Live train/test loss plot in a notebook; the final plot stays in the output."""
    def __init__(self, update_freq=50, eval_name="test"):
        self.update_freq = update_freq
        self.eval_name = eval_name  # what the evaluation loader is called in the plot ("test" or "validation")

    def after_train_batch(self, learner):
        if learner.step % self.update_freq == 0:
            self._update_plot(learner)

    def after_validate(self, learner):
        self._update_plot(learner)

    def _update_plot(self, learner):
        from IPython.display import clear_output
        clear_output(wait=True)
        plot_loss_history(learner, eval_name=self.eval_name)
        plt.show()
        if learner.history:
            h = learner.history[-1]
            print(f"last eval: epoch {h['epoch']}  step {h['step']}: train {h['train_loss']:.4f}  {self.eval_name} {h['test_loss']:.4f}")

    def after_fit(self, learner):
        self._update_plot(learner)

class SaveModel(Callback):
    def __init__(self, file_name="degradation_transformer_model.safetensors"):
        self.file_name = file_name
    def after_fit(self, learner):
        # saves weights, config, and digitizer bins (if QuantileDigitizer)
        learner.save_model(self.file_name)
