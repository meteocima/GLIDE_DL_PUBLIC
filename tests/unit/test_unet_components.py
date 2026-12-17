# tests/unit/test_unet_components.py
"""Unit tests for src/models/components/unet.py."""

import torch

from src.models.components.unet import ResidualBlock, SinusoidalPositionEmbeddings, UNet


def test_sinusoidal_embeddings_shape():
    emb = SinusoidalPositionEmbeddings(dim=64)
    time = torch.arange(4)
    out = emb(time)
    assert out.shape == (4, 64)


def test_sinusoidal_embeddings_deterministic():
    emb = SinusoidalPositionEmbeddings(dim=32)
    time = torch.tensor([0, 1, 2, 3])
    out1 = emb(time)
    out2 = emb(time)
    assert torch.allclose(out1, out2)


def test_residual_block_output_shape():
    time_emb_dim = 64
    block = ResidualBlock(in_channels=16, out_channels=32, time_emb_dim=time_emb_dim)
    x = torch.randn(2, 16, 8, 8)
    t = torch.randn(2, time_emb_dim)
    out = block(x, t)
    assert out.shape == (2, 32, 8, 8)


def test_unet_forward_shape():
    """Minimal UNet (CPU, no attention) — verifies input/output shape contract."""
    B, H, W = 2, 32, 32
    model = UNet(
        in_channels=3,
        out_channels=1,
        model_channels=16,
        channel_mult=(1, 2),
        num_res_blocks=1,
        attention_resolutions=[],  # no attention to keep test fast
        image_size=32,
        no_time_emb=True,
        dropout=0.0,
    )
    model.eval()
    x = torch.randn(B, 3, H, W)
    # timesteps arg is required by the forward signature even with no_time_emb=True
    timesteps = torch.zeros(B, dtype=torch.long)
    with torch.no_grad():
        out = model(x, timesteps)
    assert out.shape == (B, 1, H, W)
