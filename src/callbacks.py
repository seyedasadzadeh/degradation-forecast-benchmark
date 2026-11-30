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
    def __init__(self, update_freq=50):
        self.update_freq = update_freq
        self.train_losses = []
        self.test_losses = []

    def before_fit(self, learner):
        import wandb
        self.run = wandb.init(project="degradation-forecast-benchmark",
                   config = {
                       'vocab_size': learner.model.vocab_size,
                        'context_window': learner.model.context_window,
                        'embedding_dim': learner.model.tpembed.token_embed.embedding_dim,
                        'num_heads': learner.model.tbls_list[0].mha.num_heads,
                        'num_blocks': len(learner.model.tbls_list),
                        "learning_rate": learner.optim.param_groups[0]['lr'],
                        "epochs": learner.num_epochs
                        }
                    )
        self.run.log({"train_size": len(learner.train_loader), "test_size": len(learner.test_loader)})


    def after_train_batch(self, learner):
        if learner.train_idx % self.update_freq == 0:
            self.train_losses = list(learner.train_losses)
            self.run.log({"train_loss": self.train_losses[-1]})

    def after_test_batch(self, learner):
        if learner.test_idx % self.update_freq == 0:
            self.test_losses = list(learner.test_losses)
            self.run.log({"test_loss": self.test_losses[-1]})
            

    def after_epoch(self, learner):
        self.run.log({"last_test_loss": sum(self.test_losses[-50:]) / len(self.test_losses[-50:]), 
                      "epoch": learner.epoch})
    
    def after_fit(self, learner):
        import wandb
        artifact = wandb.Artifact('degradation-transformer-model', type='model')
        artifact.add_file('degradation_transformer_model.safetensors')
        artifact.add_file('degradation_transformer_model_config.json')
        digitizer_path = 'degradation_transformer_model_digitizer.npz'
        if os.path.exists(digitizer_path):
            artifact.add_file(digitizer_path)
        self.run.log_artifact(artifact)
        self.run.finish()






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
