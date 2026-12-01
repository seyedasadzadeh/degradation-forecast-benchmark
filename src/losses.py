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
