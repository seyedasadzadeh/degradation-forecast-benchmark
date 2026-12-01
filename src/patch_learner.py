"""
Training data, rollout and saving for the PatchTransformer.

Training windows are CONTEXT_WINDOW points of context plus whole future patches covering
the horizon (80 + 32 = 112 points = 14 patches of 8), scaled by the context exactly as at
forecast time. Every position is trained to predict the next patch token (teacher forcing).

Forecasting tokenizes the 80-point context into 10 patches, then repeats: predict the next
patch distribution, pick a shape, place it at the end of the curve, append its token and
levels to the input. 4 steps cover the 30-point horizon.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .benchmark import CONTEXT_WINDOW, HORIZON
from .learner import Learner
from .losses import codebook_distances
from .patch_tokenizer import normalize_windows, patch_offsets, sliding_windows

IGNORE_INDEX = -100


def n_future_patches(patch_len, horizon=HORIZON):
    return -(-horizon // patch_len)


def tokenize_windows(windows, tokenizer, context_window=CONTEXT_WINDOW):
    """Raw windows (n, length) -> tokens (n, n_patches), levels (n, n_patches, 2), (mins, spans).

    levels are the window-normalized (start, end) level of every patch: start is the value
    just before the patch (its own first point for the first patch), end its last point.
    """
    norm, scale = normalize_windows(windows, context_window)
    offsets, anchors = patch_offsets(norm, tokenizer.patch_len)
    tokens = tokenizer.encode(offsets)
    levels = np.stack([anchors, anchors + offsets[..., -1]], axis=-1)
    return tokens, levels, scale


class PatchWindowDataset(torch.utils.data.Dataset):
    """All benchmark-style windows of every episode as (tokens, levels, next-token targets)."""

    def __init__(self, episodes, tokenizer, context_window=CONTEXT_WINDOW, horizon=HORIZON):
        if context_window % tokenizer.patch_len:
            raise ValueError(f"context_window {context_window} is not a multiple of patch_len {tokenizer.patch_len}.")
        length = context_window + n_future_patches(tokenizer.patch_len, horizon) * tokenizer.patch_len
        tokens, levels, _ = tokenize_windows(sliding_windows(episodes, length), tokenizer, context_window)
        targets = np.full_like(tokens, IGNORE_INDEX)
        targets[:, :-1] = tokens[:, 1:]
        self.tokens = torch.as_tensor(tokens, dtype=torch.long)
        self.levels = torch.as_tensor(levels, dtype=torch.float32)
        self.targets = torch.as_tensor(targets, dtype=torch.long)
        self.n_patches = tokens.shape[1]

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, idx):
        return self.tokens[idx], self.levels[idx], self.targets[idx]


class PatchLearner(Learner):
    """Learner for PatchTransformer: same fit loop and callbacks, patch rollout for forecasts.

    Batches are (tokens, levels, targets), which the base fit loop passes on as
    (x, metadata, y), so model(tokens, levels) and loss(logits, targets) are called unchanged.
    """

    DECODINGS = ("mbr", "argmax", "mean")

    def __init__(self, model, optim, loss_func, train_loader, test_loader, cbs, tokenizer,
                 context_window=CONTEXT_WINDOW, device=None, grad_clip=1.0, scheduler=None):
        super().__init__(model, optim, loss_func, train_loader, test_loader, cbs, device=device, digitizer=tokenizer)
        self.tokenizer = tokenizer
        self.context_window = int(context_window)
        self.grad_clip = grad_clip
        self.scheduler = scheduler
        self.codebook = torch.as_tensor(tokenizer.codebook, dtype=torch.float32, device=self.device)
        self.distances = codebook_distances(tokenizer.codebook).to(self.device)

    def train_one_batch(self, x_batch, y_batch, metadata_batch=None, attention_mask=None):
        self.optim.zero_grad()
        logits = self.model(x_batch.to(self.device), metadata_batch.to(self.device))
        loss = self.loss_func(logits, y_batch.to(self.device))
        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optim.step()
        if self.scheduler is not None:
            self.scheduler.step()
        return loss

    # ------------------------------------------------------------------ rollout
    def _choose(self, logits, decoding, temperature):
        """Next-patch logits (batch, vocab) -> (token ids, shapes in normalized units)."""
        if temperature > 0:
            ids = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1)[:, 0]
            return ids, self.codebook[ids]
        if decoding == "argmax":
            ids = logits.argmax(dim=-1)
            return ids, self.codebook[ids]
        probs = torch.softmax(logits.float(), dim=-1)
        if decoding == "mbr":
            # minimum expected distance to the predicted distribution: the shape analogue of the median
            ids = (probs @ self.distances).argmin(dim=-1)
            return ids, self.codebook[ids]
        shapes = probs @ self.codebook  # "mean": expected shape, not necessarily a codebook entry
        ids = torch.as_tensor(self.tokenizer.encode(shapes.cpu().numpy()), device=self.device)
        return ids, shapes

    def predict(self, context, n_patches, decoding="mbr", temperature=0.0):
        """Roll out `n_patches` patches after `context` (batch, points) in the original scale.

        decoding (temperature 0):
            "mbr"    (default) the codebook shape with the smallest expected distance to the
                     predicted distribution; the shape analogue of median decoding
            "argmax" the most likely shape
            "mean"   the probability-weighted average shape
        temperature > 0 samples shapes instead.
        Returns (batch, n_patches * patch_len).
        """
        if decoding not in self.DECODINGS:
            raise ValueError(f"decoding must be one of {self.DECODINGS}, got {decoding!r}.")
        context = np.atleast_2d(np.asarray(context, dtype=np.float64))[:, -self.context_window:]
        if context.shape[1] % self.tokenizer.patch_len:
            raise ValueError(f"context length {context.shape[1]} is not a multiple of patch_len.")
        n_ctx = context.shape[1] // self.tokenizer.patch_len
        if n_ctx + n_patches - 1 > self.model.max_patches:
            raise ValueError(f"{n_ctx} context + {n_patches} predicted patches exceed max_patches={self.model.max_patches}.")

        tokens, levels, (mins, spans) = tokenize_windows(context, self.tokenizer, context.shape[1])
        tokens = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        levels = torch.as_tensor(levels, dtype=torch.float32, device=self.device)
        last = levels[:, -1, 1]
        self.model.eval()
        future = []
        with torch.no_grad():
            for _ in range(n_patches):
                ids, shapes = self._choose(self.model(tokens, levels)[:, -1], decoding, temperature)
                patch = last[:, None] + shapes
                future.append(patch)
                tokens = torch.cat([tokens, ids[:, None]], dim=1)
                levels = torch.cat([levels, torch.stack([last, patch[:, -1]], dim=-1)[:, None]], dim=1)
                last = patch[:, -1]
        future = torch.cat(future, dim=1).cpu().numpy().astype(np.float64)
        return future * spans + mins

    def forecast(self, context, horizon):
        """Benchmark interface: deterministic (mbr) patch rollout, first `horizon` points."""
        return self.predict(context, n_future_patches(self.tokenizer.patch_len, horizon))[:, :horizon]

    # ------------------------------------------------------------------ saving
    def save_model(self, filename="models/patch_transformer.safetensors"):
        """Weights, <name>_config.json (architecture + benchmark context) and <name>_tokenizer.npz."""
        from safetensors.torch import save_model

        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        save_model(self.model, str(filename))
        config = {"model_class": "PatchTransformer", **self.model.config(), "context_window_points": self.context_window}
        Path(str(filename).replace(".safetensors", "_config.json")).write_text(json.dumps(config))
        self.tokenizer.save(str(filename).replace(".safetensors", "_tokenizer.npz"))
