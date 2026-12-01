"""
PatchTransformer: a GPT-style next-token model over patch tokens (see patch_tokenizer.py).

Every position is one patch of the window. Its input is
    token embedding (the patch's shape, from the frozen codebook)
  + level embedding (a linear map of the patch's start and end level, window-normalized)
  + position embedding
and causal self-attention lets position i see patches 0..i only. The output at position i
is a distribution over the codebook for patch i+1, so one training window of n patches
gives n-1 next-token targets, exactly like language-model pre-training.
"""
import torch
import torch.nn.functional as F
from torch import nn

LEVEL_FEATURES = 2  # (start level, end level) of each patch
LEVEL_CLAMP = 20.0  # window-normalized levels beyond this carry no extra information


class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, dropout):
        super().__init__()
        if embedding_dim % num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        self.num_heads = num_heads
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim, bias=False)
        self.out = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.dropout = dropout

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    """Pre-norm transformer block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, embedding_dim, num_heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = CausalSelfAttention(embedding_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(nn.Linear(embedding_dim, 4 * embedding_dim), nn.GELU(),
                                 nn.Linear(4 * embedding_dim, embedding_dim), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        return x + self.mlp(self.norm2(x))


class PatchTransformer(nn.Module):
    def __init__(self, vocab_size, max_patches, embedding_dim=128, num_heads=4, num_blocks=4, dropout=0.1,
                 use_levels=True):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.max_patches = int(max_patches)
        self.context_window = self.max_patches  # in patches; read by the W&B callback
        self.embedding_dim = int(embedding_dim)
        self.num_heads = int(num_heads)
        self.num_blocks = int(num_blocks)
        self.dropout = float(dropout)
        self.use_levels = bool(use_levels)

        self.token_embed = nn.Embedding(self.vocab_size, self.embedding_dim)
        self.pos_embed = nn.Embedding(self.max_patches, self.embedding_dim)
        self.level_embed = nn.Linear(LEVEL_FEATURES, self.embedding_dim) if self.use_levels else None
        self.drop = nn.Dropout(self.dropout)
        self.blocks = nn.ModuleList([Block(self.embedding_dim, self.num_heads, self.dropout)
                                     for _ in range(self.num_blocks)])
        self.norm = nn.LayerNorm(self.embedding_dim)
        self.head = nn.Linear(self.embedding_dim, self.vocab_size, bias=False)
        self.head.weight = self.token_embed.weight  # weight tying, as in GPT
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def config(self):
        return {"vocab_size": self.vocab_size, "max_patches": self.max_patches, "embedding_dim": self.embedding_dim,
                "num_heads": self.num_heads, "num_blocks": self.num_blocks, "dropout": self.dropout,
                "use_levels": self.use_levels}

    def forward(self, tokens, levels=None, attention_mask=None):
        """tokens: (batch, n_patches) long; levels: (batch, n_patches, 2) float.
        Returns logits (batch, n_patches, vocab_size); position i predicts patch i+1.
        attention_mask is accepted for compatibility with Learner and ignored (no padding)."""
        t = tokens.size(1)
        if t > self.max_patches:
            raise ValueError(f"{t} patches exceed max_patches={self.max_patches}.")
        x = self.token_embed(tokens) + self.pos_embed(torch.arange(t, device=tokens.device))
        if self.level_embed is not None:
            if levels is None:
                raise ValueError("this model was built with use_levels=True and needs levels.")
            x = x + self.level_embed(levels.to(x.dtype).clamp(-LEVEL_CLAMP, LEVEL_CLAMP))
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))
