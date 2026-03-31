"""
diffusion/unet.py
Lightweight U-Net denoiser for GameNGen Mini.

Architecture mirrors the paper's approach:
- Conditioned on: (1) noisy current latent, (2) context frame latents,
  (3) action embeddings via cross-attention
- Uses velocity (v) parameterization as in the paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


# ─── Building Blocks ──────────────────────────────────────────────────────────

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal timestep embedding."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class ResBlock(nn.Module):
    """Residual block with time conditioning."""
    def __init__(self, in_ch, out_ch, time_emb_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_ch * 2)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        # Time conditioning: scale + shift
        t = self.time_mlp(F.silu(t_emb))[:, :, None, None]
        scale, shift = t.chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class CrossAttention(nn.Module):
    """
    Cross-attention for action conditioning.
    Query from image features, Key/Value from action embeddings.
    Paper: "we learn an embedding from each action into a single token
    and replace the cross attention from text into this encoded actions sequence."
    """
    def __init__(self, query_dim, context_dim, heads=4):
        super().__init__()
        self.heads = heads
        self.scale = (query_dim // heads) ** -0.5
        self.to_q = nn.Linear(query_dim, query_dim)
        self.to_k = nn.Linear(context_dim, query_dim)
        self.to_v = nn.Linear(context_dim, query_dim)
        self.to_out = nn.Linear(query_dim, query_dim)

    def forward(self, x, context):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)  # (B, HW, C)

        q = self.to_q(x_flat)
        k = self.to_k(context)
        v = self.to_v(context)

        # Multi-head split
        def split_heads(t):
            B, N, D = t.shape
            return t.reshape(B, N, self.heads, D // self.heads).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).flatten(2)
        out = self.to_out(out.flatten(1, 1).reshape(B, H*W, -1))
        return x + out.transpose(1, 2).reshape(B, C, H, W)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, context_dim, downsample=True):
        super().__init__()
        self.res1 = ResBlock(in_ch, out_ch, time_dim)
        self.res2 = ResBlock(out_ch, out_ch, time_dim)
        self.attn = CrossAttention(out_ch, context_dim)
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1) if downsample else nn.Identity()

    def forward(self, x, t_emb, context):
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        x = self.attn(x, context)
        return self.down(x), x  # Return (downsampled, skip)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, time_dim, context_dim, upsample=True):
        super().__init__()
        self.res1 = ResBlock(in_ch + skip_ch, out_ch, time_dim)
        self.res2 = ResBlock(out_ch, out_ch, time_dim)
        self.attn = CrossAttention(out_ch, context_dim)
        self.up = nn.ConvTranspose2d(out_ch, out_ch, 2, stride=2) if upsample else nn.Identity()

    def forward(self, x, skip, t_emb, context):
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x, t_emb)
        x = self.res2(x, t_emb)
        x = self.attn(x, context)
        return self.up(x)


# ─── Full U-Net ───────────────────────────────────────────────────────────────

class GameNGenUNet(nn.Module):
    """
    Lightweight U-Net for next-frame prediction.

    Input channels = noisy current frame latents + concatenated context latents
    (paper: "we concatenate [context frames] in the latent channels dimension
     to the noised latents")

    Action conditioning via cross-attention at every resolution.
    Noise augmentation level also embedded and added to time embedding.
    """

    def __init__(
        self,
        in_channels,        # Noisy latent channels + context channels concatenated
        out_channels,       # Predicted latent channels
        base_ch=config.UNET_BASE_CHANNELS,
        ch_mults=config.UNET_CHANNEL_MULTS,
        context_dim=config.ACTION_EMBED_DIM,
        noise_aug_buckets=config.NOISE_AUG_BUCKETS,
    ):
        super().__init__()
        time_dim = base_ch * 4

        # Time embedding MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_ch),
            nn.Linear(base_ch, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Noise augmentation level embedding (paper: 10 discrete buckets)
        self.noise_aug_emb = nn.Embedding(noise_aug_buckets, time_dim)

        # Initial projection
        channels = [base_ch * m for m in ch_mults]
        self.init_conv = nn.Conv2d(in_channels, base_ch, 3, padding=1)

        # Encoder
        self.downs = nn.ModuleList()
        in_ch = base_ch
        for i, out_ch in enumerate(channels):
            downsample = (i < len(channels) - 1)
            self.downs.append(DownBlock(in_ch, out_ch, time_dim, context_dim, downsample))
            in_ch = out_ch

        # Bottleneck
        self.mid_res1 = ResBlock(in_ch, in_ch, time_dim)
        self.mid_attn = CrossAttention(in_ch, context_dim)
        self.mid_res2 = ResBlock(in_ch, in_ch, time_dim)

        # Decoder
        self.ups = nn.ModuleList()
        for i, (out_ch, skip_ch) in enumerate(zip(reversed(channels[:-1]), reversed(channels[1:]))):
            upsample = (i < len(channels) - 2)
            self.ups.append(UpBlock(skip_ch, skip_ch, out_ch, time_dim, context_dim, upsample))

        # Final projection
        self.final_norm = nn.GroupNorm(8, channels[0])
        self.final_conv = nn.Conv2d(channels[0], out_channels, 3, padding=1)

    def forward(self, x, timestep, context, noise_aug_level=None):
        """
        x: (B, in_channels, H, W) — noisy latents + context frame latents
        timestep: (B,) — diffusion timestep
        context: (B, context_len, context_dim) — action embeddings
        noise_aug_level: (B,) int — noise augmentation bucket index
        """
        # Time + noise aug embedding
        t_emb = self.time_mlp(timestep)
        if noise_aug_level is not None:
            t_emb = t_emb + self.noise_aug_emb(noise_aug_level)

        # Initial conv
        h = self.init_conv(x)

        # Encoder
        skips = []
        for down in self.downs:
            h, skip = down(h, t_emb, context)
            skips.append(skip)

        # Bottleneck
        h = self.mid_res1(h, t_emb)
        h = self.mid_attn(h, context)
        h = self.mid_res2(h, t_emb)

        # Decoder
        for up, skip in zip(self.ups, reversed(skips[:-1])):
            h = up(h, skip, t_emb, context)

        return self.final_conv(F.silu(self.final_norm(h)))


if __name__ == "__main__":
    # Sanity check
    B, L = 2, config.CONTEXT_LENGTH
    latent_ch = config.LATENT_CHANNELS
    H = W = config.LATENT_SIZE

    # Input: noisy current frame + L context frames, all concatenated on channels
    in_ch = latent_ch * (1 + L)
    model = GameNGenUNet(in_channels=in_ch, out_channels=latent_ch)
    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model params: {total:.2f}M")

    x = torch.randn(B, in_ch, H, W)
    t = torch.randint(0, 1000, (B,))
    ctx = torch.randn(B, L, config.ACTION_EMBED_DIM)
    noise_level = torch.randint(0, config.NOISE_AUG_BUCKETS, (B,))

    out = model(x, t, ctx, noise_level)
    print(f"Input: {x.shape} → Output: {out.shape}")
    print("✅ U-Net OK")
