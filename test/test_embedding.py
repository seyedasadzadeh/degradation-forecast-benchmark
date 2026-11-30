import torch

from src.model import DegradationTransformer


def test_token_embedding_shape():
    model = DegradationTransformer(
        vocab_size=100,
        context_window=80,
        embedding_dim=64,
        num_heads=8,
        num_blocks=1,
        metadata_dim=7,
        use_padding=True,
        min_context_window=30,
    )
    x = torch.randint(0, 100, (32, 40))
    out = model.tpembed.token_embed(x)
    assert out.shape == (32, 40, 64)  # (batch_size, seq_len, embedding_dim)
