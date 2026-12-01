import torch
import torch.nn as nn
import torch.nn.functional as F


class DistanceWeightedCELoss(nn.Module):
    """
    Cross-entropy loss where each sample is weighted by the distance of the
    true token from a reference token (typically the token corresponding to
    y_norm = 1.0, i.e. the window max).

    Tokens at or below token_ref get weight 1.0.
    Tokens above token_ref get weight 1 + alpha * (token - token_ref).

    This forces the model to pay attention to rare high-value tokens
    (large degradation jumps) rather than defaulting to the safe prediction
    of token_ref.

    Args:
        token_ref:  Token index corresponding to y_norm = 1.0.
                    For UniformDigitizer(vocab_size=1000, max_val=1.3):
                        token_ref = digitizer.digitize_np(np.array([[1.0]])).item()
        alpha:      Penalty scale. Weight for token t = 1 + alpha * max(0, t - token_ref).
                    alpha=0.01 gives token 999 a weight of ~3.3x; alpha=0.1 gives ~24x.
        vocab_size: Must match model.vocab_size.
    """

    def __init__(self, token_ref: int, alpha: float = 0.01, vocab_size: int = 1000):
        super().__init__()
        self.token_ref = token_ref
        self.alpha = alpha
        indices = torch.arange(vocab_size, dtype=torch.float32)
        weights = 1.0 + alpha * torch.clamp(indices - token_ref, min=0.0)
        self.register_buffer("weights", weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits:  (batch, vocab_size)
        targets: (batch,) — true token indices (long)
        """
        sample_weights = self.weights.to(targets.device)[targets]  # (batch,)
        ce = F.cross_entropy(logits, targets, reduction="none")  # (batch,)
        return (sample_weights * ce).mean()

    def extra_repr(self):
        return f"token_ref={self.token_ref}, alpha={self.alpha}, vocab_size={len(self.weights)}"


def codebook_distances(codebook):
    """Mean absolute difference between every pair of codebook shapes, (vocab, vocab)."""
    codebook = torch.as_tensor(codebook, dtype=torch.float32)
    return torch.cdist(codebook, codebook, p=1) / codebook.shape[1]


class ShapeAwareCELoss(nn.Module):
    """
    Cross-entropy against a soft target spread over shapes similar to the true one.

    For patch tokens the ids carry no order, so "almost right" must be measured in shape
    space: predicting a shape that differs from the true one by a tiny offset should cost
    less than predicting a completely different shape. The target for true token t is

        q(j) proportional to exp(-d(j, t) / temperature_t)

    with d the mean absolute difference between codebook shapes j and t.

    true_mass (default 0.5): each token gets its own temperature so that the true shape keeps
        this share of its target and the rest goes to its neighbours, in proportion to their
        similarity. Temperatures are capped at the median nearest-neighbour distance, so an
        isolated shape (rare, e.g. a knee) keeps more of its target instead of sharing it
        with dissimilar shapes. true_mass=1 gives plain one-hot cross-entropy.
    temperature: one fixed temperature for every token instead (0: one-hot).

    logits: (..., vocab) ; targets: (...) long, positions equal to ignore_index are skipped.
    """

    def __init__(self, codebook, true_mass=0.5, temperature=None, ignore_index=-100):
        super().__init__()
        distances = codebook_distances(codebook).double()
        k = len(distances)
        self.ignore_index = ignore_index
        self.true_mass = None if temperature is not None else float(true_mass)
        if temperature is not None:
            temps = torch.full((k,), float(temperature), dtype=torch.float64)
        elif self.true_mass >= 1:
            temps = torch.zeros(k, dtype=torch.float64)
        else:
            nearest = (distances + torch.diag(torch.full((k,), float("inf"), dtype=torch.float64))).min(dim=1).values
            cap = float(nearest.median())
            lo = torch.full((k,), 1e-6 * cap, dtype=torch.float64)
            hi = torch.full((k,), cap, dtype=torch.float64)
            for _ in range(60):  # bisection on log temperature: true mass falls as temperature rises
                mid = (lo * hi).sqrt()
                mass = torch.softmax(-distances / mid[:, None], dim=1).diagonal()
                lo = torch.where(mass > self.true_mass, mid, lo)
                hi = torch.where(mass > self.true_mass, hi, mid)
            temps = hi
        self.register_buffer("temperatures", temps.float())
        if bool((temps == 0).all()):
            soft = torch.eye(k)
        else:
            soft = torch.softmax(-distances / temps.clamp_min(1e-12)[:, None], dim=1).float()
        self.register_buffer("soft_targets", soft)

    def forward(self, logits, targets):
        logits = logits.reshape(-1, logits.size(-1))
        targets = targets.reshape(-1)
        keep = targets != self.ignore_index
        q = self.soft_targets.to(logits.device)[targets[keep]]
        return -(q * F.log_softmax(logits[keep].float(), dim=-1)).sum(dim=-1).mean()

    def true_token_mass(self):
        """Share of the soft target on the true token itself (per token)."""
        return self.soft_targets.diagonal()

    def extra_repr(self):
        rule = f"true_mass={self.true_mass}" if self.true_mass is not None else f"temperature={float(self.temperatures[0]):.4g}"
        return f"vocab_size={len(self.soft_targets)}, {rule}"
