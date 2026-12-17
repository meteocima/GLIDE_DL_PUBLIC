"""U-Net architecture with residual blocks and optional attention."""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for timesteps."""

    def __init__(self, dim: int):
        """Initialize embeddings.

        Args:
            dim: Embedding dimension
        """
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            time: Time tensor [B]

        Returns:
            Time embeddings [B, dim]
        """
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with time embedding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.1,
        film: bool = False,
        concrete_dropout: bool = False,
    ):
        """Initialize residual block.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            time_emb_dim: Time embedding dimension
            dropout: Dropout rate
            film: If True the embedding scales and shifts every channel after the
                second normalization (FiLM, ADR 0011); otherwise it is added after
                the first convolution, as in every existing checkpoint.
            concrete_dropout: If True the dropout before conv2 drops whole channels with a
                learned probability (`SpatialConcreteDropout`, ADR 0017 comparator) and
                `dropout` is unused.
        """
        super().__init__()
        self.film = film

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        self.time_mlp = nn.Linear(time_emb_dim, out_channels * (2 if film else 1))

        self.norm1 = nn.GroupNorm(8, in_channels)  # Normalize input channels
        self.norm2 = nn.GroupNorm(8, out_channels)

        # A comparator's layer, imported only when asked for (issue #64); `Emulator` checks for
        # it first, so that in the model-only release the error names the arm and its code.
        if concrete_dropout:
            from src.models.components.concrete_dropout import SpatialConcreteDropout

            self.dropout = SpatialConcreteDropout(out_channels)
        else:
            self.dropout = nn.Dropout(dropout)

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor [B, C, H, W]
            t: Time embedding [B, time_emb_dim]

        Returns:
            Output tensor [B, C, H, W]
        """
        h = self.conv1(F.silu(self.norm1(x)))
        time_emb = self.time_mlp(F.silu(t))[:, :, None, None]

        if self.film:
            scale, shift = time_emb.chunk(2, dim=1)
            h = self.norm2(h) * (1 + scale) + shift
        else:
            h = self.norm2(h + time_emb)

        h = self.conv2(self.dropout(F.silu(h)))

        return h + self.shortcut(x)


class AttentionBlock(nn.Module):
    """Self-attention block."""

    def __init__(self, channels: int, num_heads: int = 4):
        """Initialize attention block.

        Args:
            channels: Number of channels
            num_heads: Number of attention heads
        """
        super().__init__()

        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            Output tensor [B, C, H, W]
        """
        B, C, H, W = x.shape

        h = self.norm(x)
        qkv = self.qkv(h)

        # Reshape for multi-head attention
        qkv = qkv.reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # (3, B, heads, HW, C//heads)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Attention
        scale = (C // self.num_heads) ** -0.5
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)

        # Apply attention to values
        h = torch.matmul(attn, v)

        # Reshape back
        h = h.permute(0, 1, 3, 2).reshape(B, C, H, W)
        h = self.proj(h)

        return x + h


class UNet(nn.Module):
    """U-Net with residual blocks, attention, and optional time embeddings."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        model_channels: int = 64,
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = None,
        channel_mult: Tuple[int, ...] = (1, 2, 4, 8),
        num_heads: int = 4,
        dropout: float = 0.1,
        use_conditioning: bool = False,
        condition_dim: int = 128,
        no_time_emb: bool = False,
        image_size: int = 256,
        film: bool = False,
        concrete_dropout: bool = False,
    ):
        """Initialize U-Net.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            model_channels: Base channel count
            num_res_blocks: Number of residual blocks per resolution
            attention_resolutions: Resolutions to apply attention at
            channel_mult: Channel multiplier for each resolution
            num_heads: Number of attention heads
            dropout: Dropout rate
            use_conditioning: Whether to use conditioning
            condition_dim: Conditioning dimension
            no_time_emb: If True, skip time embedding (for supervised regression).
                         A single learned bias replaces the sinusoidal time MLP.
            film: If True every residual block applies the embedding as FiLM (a scale
                  and a shift per channel) instead of adding it.
            concrete_dropout: If True every residual block's dropout is a spatial concrete
                  dropout with its own learned p (ADR 0017 comparator).
        """
        super().__init__()

        if attention_resolutions is None:
            attention_resolutions = [16, 8]

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.channel_mult = tuple(channel_mult)
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = set(attention_resolutions)
        self.use_conditioning = use_conditioning
        self.no_time_emb = no_time_emb
        self.image_size = image_size

        # Time embedding
        time_emb_dim = model_channels * 4
        self.time_emb_dim = time_emb_dim  # for heads built on the decoder features
        if no_time_emb:
            # Single learned bias vector — same shape expected by ResidualBlock.time_mlp
            self.time_bias = nn.Parameter(torch.zeros(time_emb_dim))
        else:
            self.time_mlp = nn.Sequential(
                SinusoidalPositionEmbeddings(model_channels),
                nn.Linear(model_channels, time_emb_dim),
                nn.SiLU(),
                nn.Linear(time_emb_dim, time_emb_dim),
            )

        # Conditioning embedding
        if use_conditioning:
            self.cond_mlp = nn.Sequential(
                nn.Linear(condition_dim, time_emb_dim),
                nn.SiLU(),
                nn.Linear(time_emb_dim, time_emb_dim),
            )

        # Input layer
        self.input_layer = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)

        # Downsampling
        self.down_blocks = nn.ModuleList()
        channels = [model_channels]
        ch = model_channels
        ds = 1  # Current downsampling factor
        self.level_ends = []  # index in down_blocks of each level's last residual block

        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResidualBlock(
                        ch, model_channels * mult, time_emb_dim, dropout, film, concrete_dropout
                    )
                ]
                ch = model_channels * mult

                # Add attention at specified resolutions (image_size / ds must be in attention_resolutions)
                # e.g. image_size=256, ds=32 → res=8 → attention placed at 8×8 feature maps
                res = self.image_size // ds
                if res in self.attention_resolutions:
                    layers.append(AttentionBlock(ch, num_heads))

                self.down_blocks.append(nn.ModuleList(layers))
                channels.append(ch)
            self.level_ends.append(len(self.down_blocks) - 1)

            # Downsample
            if level != len(channel_mult) - 1:
                self.down_blocks.append(
                    nn.ModuleList([nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)])
                )
                channels.append(ch)
                ds *= 2  # Update downsampling factor

        # Middle - always add attention at lowest resolution
        res = self.image_size // ds
        middle_layers = [ResidualBlock(ch, ch, time_emb_dim, dropout, film, concrete_dropout)]
        if res in self.attention_resolutions:
            middle_layers.append(AttentionBlock(ch, num_heads))
        middle_layers.append(ResidualBlock(ch, ch, time_emb_dim, dropout, film, concrete_dropout))
        self.middle_block = nn.ModuleList(middle_layers)

        # Upsampling
        self.up_blocks = nn.ModuleList()

        for level, mult in enumerate(reversed(channel_mult)):
            for i in range(num_res_blocks + 1):
                layers = [
                    ResidualBlock(
                        ch + channels.pop(),
                        model_channels * mult,
                        time_emb_dim,
                        dropout,
                        film,
                        concrete_dropout,
                    )
                ]
                ch = model_channels * mult

                # Add attention only at specified resolutions
                res = self.image_size // ds
                if res in self.attention_resolutions:
                    layers.append(AttentionBlock(ch, num_heads))

                # Upsample (resolution increases, downsampling factor decreases)
                if level != len(channel_mult) - 1 and i == num_res_blocks:
                    layers.append(nn.ConvTranspose2d(ch, ch, kernel_size=4, stride=2, padding=1))
                    ds //= 2  # Update downsampling factor (resolution doubles)

                self.up_blocks.append(nn.ModuleList(layers))

        # Output layer
        self.output_layer = nn.Sequential(
            nn.GroupNorm(8, model_channels),
            nn.SiLU(),
            nn.Conv2d(model_channels, out_channels, kernel_size=3, padding=1),
        )

    # ------------------------------------------------------------------
    # Decomposed forward: encode / middle / decode
    # ------------------------------------------------------------------

    def get_time_embedding(
        self,
        batch_size: int,
        device: torch.device,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the time/conditioning embedding vector.

        Args:
            batch_size: Number of samples in the batch.
            device: Target device.
            condition: Optional conditioning tensor [B, condition_dim].

        Returns:
            t_emb: [B, time_emb_dim]
        """
        if self.no_time_emb:
            t_emb = self.time_bias.unsqueeze(0).expand(batch_size, -1).clone()
        else:
            timesteps = torch.zeros(batch_size, dtype=torch.long, device=device)
            t_emb = self.time_mlp(timesteps)

        if self.use_conditioning and condition is not None:
            t_emb = t_emb + self.cond_mlp(condition)

        return t_emb

    def encode(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        level_noise: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Encoder path: input_layer + down_blocks.

        Args:
            x: [B, C, H, W]
            t_emb: [B, time_emb_dim]
            level_noise: one tensor per level of `channel_mult`, added to the output of
                that level's last residual block, before the downsampling (the SDE U-Net's
                Euler-Maruyama step, ADR 0017); it reaches the decoder through the skips.

        Returns:
            (h, hs) where h is the bottleneck tensor and hs is the list of
            skip-connection tensors (consumed by :meth:`decode`).
        """
        if level_noise is not None and len(level_noise) != len(self.level_ends):
            raise ValueError(f"level_noise needs {len(self.level_ends)} tensors")
        ends = dict(zip(self.level_ends, level_noise)) if level_noise is not None else {}
        h = self.input_layer(x)
        hs = [h]
        for i, block in enumerate(self.down_blocks):
            for layer in block:
                if isinstance(layer, ResidualBlock):
                    h = layer(h, t_emb)
                else:
                    h = layer(h)
            if i in ends:
                h = h + ends[i]
            hs.append(h)
        return h, hs

    def middle_forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """Middle (bottleneck) block.

        Args:
            h: Encoder output [B, C_mid, H', W']
            t_emb: [B, time_emb_dim]

        Returns:
            [B, C_mid, H', W']
        """
        for layer in self.middle_block:
            if isinstance(layer, ResidualBlock):
                h = layer(h, t_emb)
            else:
                h = layer(h)
        return h

    def decode(self, h: torch.Tensor, hs: List[torch.Tensor], t_emb: torch.Tensor) -> torch.Tensor:
        """Decoder path: up_blocks + output_layer.

        Args:
            h: Bottleneck tensor [B, C_mid, H', W']
            hs: Skip-connection list (will be consumed via pop).
            t_emb: [B, time_emb_dim]

        Returns:
            [B, out_channels, H, W]
        """
        for block in self.up_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            for layer in block:
                if isinstance(layer, ResidualBlock):
                    h = layer(h, t_emb)
                else:
                    h = layer(h)
        return self.output_layer(h)

    def decode_features(
        self, h: torch.Tensor, hs: List[torch.Tensor], t_emb: torch.Tensor
    ) -> torch.Tensor:
        """Decoder path without final output_layer.

        Same up-block logic as :meth:`decode`, but returns the pre-output
        feature tensor instead of applying ``self.output_layer``.  This
        allows external heads (e.g. probabilistic μ/σ/exceedance) to
        branch off from the shared decoder features.

        Args:
            h: Bottleneck tensor [B, C_mid, H', W']
            hs: Skip-connection list (will be consumed via pop).
            t_emb: [B, time_emb_dim]

        Returns:
            [B, model_channels, H, W]
        """
        for block in self.up_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            for layer in block:
                if isinstance(layer, ResidualBlock):
                    h = layer(h, t_emb)
                else:
                    h = layer(h)
        return h

    # ------------------------------------------------------------------
    # Original forward (delegates to encode / middle / decode)
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor [B, C, H, W]
            timesteps: Timestep tensor [B]
            condition: Optional conditioning tensor [B, condition_dim]

        Returns:
            Output tensor [B, C, H, W]
        """
        t_emb = self.get_time_embedding(x.shape[0], x.device, condition)
        h, hs = self.encode(x, t_emb)
        h = self.middle_forward(h, t_emb)
        return self.decode(h, hs, t_emb)
