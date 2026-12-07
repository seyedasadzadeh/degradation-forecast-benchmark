import numpy as np
import torch

from .preprocessing import UniformDigitizer, QuantileDigitizer, WindowNormalizer, context_metadata

class Learner():
    def __init__(self, model, optim, loss_func, train_loader, test_loader, cbs, device=None, digitizer=None):
        # device: torch.device or string like 'cpu'/'cuda'. If None, auto-detect.
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        # move model to device
        self.model = model.to(self.device)
        self.optim = optim
        # Losses with buffers (e.g. DistanceWeightedCELoss.weights) must live on the same device
        if isinstance(loss_func, torch.nn.Module):
            loss_func = loss_func.to(self.device)
        self.loss_func = loss_func
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.cbs = cbs
        self.train_losses = []
        self.test_losses = []

        self.normalizer = WindowNormalizer()
        self.digitizer = digitizer if digitizer is not None else UniformDigitizer(model.vocab_size)

    def train_one_batch(self, x_batch, y_batch, metadata_batch=None, attention_mask=None):
        self.optim.zero_grad()
        # Move batch to device
        x_batch = x_batch.to(self.device)
        y_batch = y_batch.to(self.device)
        if metadata_batch is not None:
            metadata_batch = metadata_batch.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        # Forward pass
        y_predict = self.model(x_batch, metadata_batch, attention_mask=attention_mask)
        # Compute loss
        loss = self.loss_func(y_predict, y_batch)
        # Backward pass
        loss.backward()
        # Update weights
        self.optim.step()
        return loss

    def test_one_batch(self, x_batch, y_batch, metadata_batch=None, attention_mask=None):
        with torch.no_grad():        
            # Move batch to device
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            if metadata_batch is not None:
                metadata_batch = metadata_batch.to(self.device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            # Forward pass
            y_test_predict = self.model(x_batch, metadata_batch, attention_mask=attention_mask)
            # Compute loss
            loss = self.loss_func(y_test_predict, y_batch)

            return loss

    def _unpack_supervised_batch(self, batch):
        if len(batch) == 2:
            x_batch, y_batch = batch
            metadata_batch = None
            attention_mask = None
        elif len(batch) == 3:
            x_batch, metadata_batch, y_batch = batch
            attention_mask = None
        elif len(batch) == 4:
            x_batch, metadata_batch, attention_mask, y_batch = batch
        else:
            raise ValueError(f"Expected supervised batch with 2, 3, or 4 tensors, got {len(batch)}.")
        return x_batch, metadata_batch, attention_mask, y_batch

    def fit(self, num_epochs, eval_every=None):
        """Train for `num_epochs` epochs.

        The test loader is evaluated at the end of every epoch and, if `eval_every`
        is set, also every `eval_every` training batches. Each evaluation appends
        {step, epoch, train_loss, test_loss} to `self.history`, where train_loss is
        the mean training loss since the previous evaluation and test_loss is the
        mean over the whole test loader. Keep the test loader small if you
        evaluate often (e.g. a fixed random subset of the validation set).
        """
        self.num_epochs = num_epochs
        self.history = []
        self.step = 0
        self._train_losses_since_eval = []
        for cb in self.cbs:
            cb.before_fit(self)

        for epoch in range(num_epochs):
            self.epoch = epoch
            for cb in self.cbs:
                cb.before_epoch(self)

            # train loop
            for i, batch in enumerate(self.train_loader):
                self.model.train()
                x_batch, metadata_batch, attention_mask, y_batch = self._unpack_supervised_batch(batch)
                self.train_idx = i
                for cb in self.cbs:
                    cb.before_train_batch(self)
                # store floats: keeping loss tensors would keep autograd graphs alive
                self.last_train_loss = self.train_one_batch(x_batch, y_batch, metadata_batch, attention_mask).item()
                self.train_losses.append(self.last_train_loss)
                self._train_losses_since_eval.append(self.last_train_loss)
                self.step += 1
                for cb in self.cbs:
                    cb.after_train_batch(self)
                if eval_every and self.step % eval_every == 0:
                    self.validate()

            # end-of-epoch evaluation (skip if a periodic one just ran on this step)
            if not self.history or self.history[-1]["step"] != self.step:
                self.validate()

            for cb in self.cbs:
                cb.after_epoch(self)

        for cb in self.cbs:
            cb.after_fit(self)

    def validate(self):
        """Mean loss over the test loader; appends one entry to `self.history`."""
        self.model.eval()
        batch_losses, batch_sizes = [], []
        for i, batch in enumerate(self.test_loader):
            x_batch, metadata_batch, attention_mask, y_batch = self._unpack_supervised_batch(batch)
            self.test_idx = i
            for cb in self.cbs:
                cb.before_test_batch(self)
            self.last_test_loss = self.test_one_batch(x_batch, y_batch, metadata_batch, attention_mask).item()
            self.test_losses.append(self.last_test_loss)
            batch_losses.append(self.last_test_loss)
            batch_sizes.append(len(y_batch))
            for cb in self.cbs:
                cb.after_test_batch(self)
        self.model.train()

        test_loss = float(np.average(batch_losses, weights=batch_sizes))
        since = self._train_losses_since_eval
        train_loss = float(np.mean(since)) if since else float("nan")
        self._train_losses_since_eval = []
        self.history.append({"step": self.step, "epoch": self.epoch, "train_loss": train_loss, "test_loss": test_loss})
        for cb in self.cbs:
            cb.after_validate(self)
        return test_loss

    DECODINGS = ("median", "argmax")

    def predict(self, x, num_periods=60, decoding="median", temperature=0.0, top_k=None, top_p=None):
        """
        Autoregressive rollout: predict one step, append it to the context,
        and repeat for `num_periods` steps. The model only ever sees its own
        predictions after the first step.

        Args:
            x: numpy array or tensor, shape (context,) or (batch, context).
                Contexts longer than the model's context window are truncated
                to the most recent `context_window` points.
            num_periods: number of future steps to predict.
            decoding: deterministic rule used when temperature == 0.
                "median" (default): the token where the cumulative probability
                    first reaches 0.5. Robust when the distribution has a sharp
                    spike on "repeat last value" plus probability mass spread
                    over many "move" tokens.
                "argmax": the single most likely token. Tends to lock onto the
                    "repeat last value" spike and roll out a flat line.
            temperature: 0.0 (default) uses `decoding`; >0.0 samples from the
                model distribution instead (stochastic).
            top_k: if set (with temperature > 0), sample only from the top k tokens.
            top_p: if set (with temperature > 0), nucleus sampling.

        Returns:
            numpy array of shape (batch, num_periods) in the original value scale.
        """
        if decoding not in self.DECODINGS:
            raise ValueError(f"decoding must be one of {self.DECODINGS}, got {decoding!r}.")
        self.model.eval()

        # Convert to torch and add batch dim if needed
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
        else:
            x = torch.as_tensor(x, dtype=torch.float32).to(self.device)

        if len(x.shape) == 1:
            x = x.unsqueeze(0)  # Add batch dimension
        input_length = x.shape[-1]
        min_context_window = getattr(self.model, "min_context_window", None)
        if min_context_window is not None and input_length < min_context_window:
            raise ValueError(
                f"Input context length {input_length} is shorter than the model minimum "
                f"context length {min_context_window}."
            )

        with torch.no_grad():
            for _ in range(num_periods):
                x_input = x[:, -self.model.context_window:]
                real_context_len = x_input.shape[-1]

                # Normalize (convert to numpy for normalizer)
                x_np = x_input.cpu().numpy()
                x_norm, par = self.normalizer.normalize(x_np)
                metadata = None
                if getattr(self.model, "metadata_dim", 0) > 0:
                    metadata_kwargs = {}
                    if getattr(self.model, "use_padding", False):
                        metadata_kwargs = {
                            "context_length": real_context_len,
                            "max_context_window": self.model.context_window,
                        }
                    metadata = context_metadata(x_np, **metadata_kwargs)
                    metadata = torch.tensor(metadata, dtype=torch.float32, device=self.device)

                # Digitize, left-padding short contexts if the model supports it
                x_dig = self.digitizer.digitize_np(x_norm)
                attention_mask = None
                if getattr(self.model, "use_padding", False) and real_context_len < self.model.context_window:
                    padded = np.full(
                        (x_dig.shape[0], self.model.context_window),
                        self.model.pad_token_id,
                        dtype=np.int64,
                    )
                    padded[:, -real_context_len:] = x_dig
                    attention_mask_np = np.zeros((x_dig.shape[0], self.model.context_window), dtype=np.float32)
                    attention_mask_np[:, -real_context_len:] = 1.0
                    x_dig = padded
                    attention_mask = torch.tensor(attention_mask_np, dtype=torch.float32, device=self.device)
                elif getattr(self.model, "use_padding", False):
                    attention_mask = torch.ones(x_dig.shape, dtype=torch.float32, device=self.device)
                x_dig = torch.tensor(x_dig, dtype=torch.long, device=self.device)

                logits = self.model(x_dig, metadata, attention_mask=attention_mask)  # (batch_size, vocab_size)

                if temperature == 0 and decoding == "argmax":
                    yhat_token = torch.argmax(logits, dim=-1).unsqueeze(-1)
                elif temperature == 0:
                    # Median token: first index where the CDF reaches 0.5
                    cdf = torch.cumsum(torch.softmax(logits.float(), dim=-1), dim=-1)
                    yhat_token = (cdf < 0.5).sum(dim=-1, keepdim=True).clamp(max=logits.size(-1) - 1)
                else:
                    logits = logits / temperature

                    if top_k is not None:
                        k = min(top_k, logits.size(-1))
                        indices_to_remove = logits < torch.topk(logits, k)[0][..., -1, None]
                        logits[indices_to_remove] = -float('Inf')

                    if top_p is not None:
                        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                        # Remove tokens above the threshold, but always keep the first one
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0
                        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                        logits[indices_to_remove] = -float('Inf')

                    probs = torch.softmax(logits, dim=-1)
                    yhat_token = torch.multinomial(probs, num_samples=1)

                # De-digitize, denormalize, and feed the prediction back as context
                yhat_norm = self.digitizer.de_digitize_np(yhat_token.cpu().numpy())
                predicted_y = self.normalizer.denormalize(yhat_norm, par)
                predicted_y_torch = torch.tensor(predicted_y, dtype=torch.float32, device=self.device)
                x = torch.cat([x, predicted_y_torch], dim=1)

        return x[:, input_length:].cpu().numpy()

    def forecast(self, context, horizon):
        """Benchmark interface: deterministic median-decoded rollout of `horizon` steps."""
        return self.predict(context, num_periods=horizon, decoding="median", temperature=0.0)

    def save_model(self, filename="model.safetensors"):
        from safetensors.torch import save_model
        import json

        from pathlib import Path
        filename = str(filename)
        Path(filename).parent.mkdir(parents=True, exist_ok=True)

        # Save model weights
        save_model(self.model, filename)

        # Save config
        config = {
            'vocab_size': self.model.vocab_size,
            'context_window': self.model.context_window,
            'embedding_dim': self.model.tpembed.token_embed.embedding_dim,
            'num_heads': self.model.tbls_list[0].mha.num_heads,
            'num_blocks': len(self.model.tbls_list),
            'metadata_dim': getattr(self.model, 'metadata_dim', 0),
            'pad_token_id': getattr(self.model, 'pad_token_id', None),
            'use_padding': getattr(self.model, 'use_padding', False),
            'min_context_window': getattr(self.model, 'min_context_window', None),
        }
        config_filename = filename.replace('.safetensors', '_config.json')
        with open(config_filename, 'w') as f:
            json.dump(config, f)

        # Save the digitizer (settings or quantile bins) so the model can be reloaded on its own
        from .model_store import save_digitizer
        save_digitizer(self.digitizer, filename)


class ChunkLearner(Learner):
    """
    Learner for ChunkTransformer. Training is the same as Learner; predicting
    is different: the context is cut into chunk tokens, the model predicts the
    next chunk, and each chunk is chained onto the last value.
    """

    def __init__(self, model, library, *args, **kwargs):
        super().__init__(model, *args, **kwargs)
        self.library = np.asarray(library, dtype=np.float64)  # (vocab_size, chunk_size)

    def predict(self, x, num_periods=30, decoding="argmax"):
        """
        Roll out chunks until num_periods values are predicted.

        decoding: "argmax" uses the most likely chunk; "mean" uses the
        probability-weighted average of all chunks (smoother, often lower error).
        Returns numpy array (batch, num_periods) in the original value scale.
        """
        from .chunking import FLOOR, chunk_episodes, nearest

        self.model.eval()
        n, size = self.model.context_chunks, self.library.shape[1]
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        recent = x[:, -(n * (size - 1) + 1):]  # chunks aligned to end exactly at the last value
        tokens = nearest(chunk_episodes(recent, size), self.library).reshape(len(x), n)
        last, pieces = x[:, -1], []
        with torch.no_grad():
            while len(pieces) * (size - 1) < num_periods:
                logits = self.model(torch.tensor(tokens[:, -n:], device=self.device))
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                if decoding == "argmax":
                    token = probs.argmax(1)
                    chunk = self.library[token]
                else:
                    chunk = probs @ self.library
                    token = nearest(chunk, self.library)
                chunk = last[:, None] + chunk * np.maximum(last, FLOOR)[:, None]
                pieces.append(chunk[:, 1:])
                last = chunk[:, -1]
                tokens = np.concatenate([tokens, token[:, None]], axis=1)
        return np.concatenate(pieces, axis=1)[:, :num_periods]

    def forecast(self, context, horizon):
        """Benchmark interface."""
        return self.predict(context, num_periods=horizon)

    def save_model(self, filename="models/chunk_transformer.safetensors"):
        """Weights + config (.json) + chunk library (.npy) next to each other."""
        import json
        from pathlib import Path
        from safetensors.torch import save_model

        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        save_model(self.model, filename)
        m = self.model
        config = {"vocab_size": m.vocab_size, "context_chunks": m.context_chunks,
                  "embedding_dim": m.embed.token_embed.embedding_dim,
                  "num_heads": m.blocks[0].mha.num_heads, "num_blocks": len(m.blocks)}
        Path(filename.replace(".safetensors", "_config.json")).write_text(json.dumps(config))
        np.save(filename.replace(".safetensors", "_library.npy"), self.library)


def load_chunk_learner(filename, device=None):
    """Rebuild a ChunkLearner (for predicting) from files written by ChunkLearner.save_model."""
    import json
    from pathlib import Path
    from safetensors.torch import load_model
    from .model import ChunkTransformer

    config = json.loads(Path(filename.replace(".safetensors", "_config.json")).read_text())
    model = ChunkTransformer(**config)
    load_model(model, filename)
    library = np.load(filename.replace(".safetensors", "_library.npy"))
    return ChunkLearner(model, library, None, None, None, None, cbs=[], device=device)
