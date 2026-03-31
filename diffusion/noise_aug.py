"""
diffusion/noise_aug.py
Noise augmentation for stable autoregressive generation.

This is one of the paper's key contributions:
"We corrupt context frames by adding a varying amount of Gaussian noise
to encoded frames in training time, while providing the noise level as input
to the model, following Ho et al. (2021)."

Without this, quality degrades in <20 frames. With it, stable for minutes.
"""

import torch
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class NoiseAugmentation:
    """
    Adds noise to context frames during training to bridge the gap between
    teacher-forcing training and autoregressive inference.

    During training:
    - Sample a noise level α uniformly ∈ [0, α_max]
    - Add that amount of Gaussian noise to context frame latents
    - Pass the noise level bucket index as an additional conditioning signal

    During inference:
    - Control noise level to maximize quality (paper: even 0 works much better)
    """

    def __init__(
        self,
        max_noise_level=config.NOISE_AUG_MAX,
        n_buckets=config.NOISE_AUG_BUCKETS,
    ):
        self.max_noise_level = max_noise_level
        self.n_buckets = n_buckets
        # Discretize noise levels into buckets
        self.bucket_edges = torch.linspace(0, max_noise_level, n_buckets + 1)

    def get_bucket(self, noise_level: float) -> int:
        """Discretize continuous noise level to bucket index."""
        for i in range(self.n_buckets):
            if noise_level <= self.bucket_edges[i + 1]:
                return i
        return self.n_buckets - 1

    def augment(self, context_latents: torch.Tensor, training: bool = True):
        """
        Args:
            context_latents: (B, L, C, H, W) — batch of context frame latents
            training: If True, sample random noise level. If False, use 0.

        Returns:
            augmented_latents: (B, L, C, H, W) — noisy context frames
            noise_bucket: (B,) int tensor — bucket indices for conditioning
        """
        B = context_latents.shape[0]

        if not training:
            # At inference, noise level 0 → bucket 0
            return context_latents, torch.zeros(B, dtype=torch.long)

        # Sample noise level per batch item
        noise_levels = torch.rand(B) * self.max_noise_level  # (B,)
        buckets = torch.tensor(
            [self.get_bucket(nl.item()) for nl in noise_levels],
            dtype=torch.long
        )

        # Add Gaussian noise: augmented = sqrt(1-α²) * latent + α * N(0,I)
        # Using simple linear interpolation (not full diffusion schedule)
        alphas = noise_levels[:, None, None, None, None]  # (B,1,1,1,1)
        noise = torch.randn_like(context_latents)
        augmented = (1 - alphas) * context_latents + alphas * noise

        return augmented, buckets

    def augment_single(self, context_latents: torch.Tensor, noise_level: float = 0.0):
        """Augment with a specific noise level (useful at inference)."""
        bucket = self.get_bucket(noise_level)
        bucket_t = torch.tensor([bucket], dtype=torch.long)

        if noise_level == 0.0:
            return context_latents, bucket_t

        noise = torch.randn_like(context_latents)
        augmented = (1 - noise_level) * context_latents + noise_level * noise
        return augmented, bucket_t


class SimpleEncoder(torch.nn.Module):
    """
    Lightweight frame encoder: maps (B, 3, H, W) pixels → (B, C, H/4, W/4) latents.
    Replaces the VAE encoder from Stable Diffusion.
    """

    def __init__(self, in_channels=3, latent_channels=config.LATENT_CHANNELS):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, 32, 3, padding=1),
            torch.nn.SiLU(),
            torch.nn.Conv2d(32, 64, 4, stride=2, padding=1),   # /2
            torch.nn.SiLU(),
            torch.nn.Conv2d(64, 64, 4, stride=2, padding=1),   # /2 → /4 total
            torch.nn.SiLU(),
            torch.nn.Conv2d(64, latent_channels, 3, padding=1),
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Conv2d(latent_channels, 64, 3, padding=1),
            torch.nn.SiLU(),
            torch.nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1),  # ×2
            torch.nn.SiLU(),
            torch.nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # ×2
            torch.nn.SiLU(),
            torch.nn.Conv2d(32, in_channels, 3, padding=1),
            torch.nn.Sigmoid(),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))


if __name__ == "__main__":
    aug = NoiseAugmentation()
    ctx = torch.randn(4, 8, 4, 16, 16)  # (B, L, C, H, W)
    aug_ctx, buckets = aug.augment(ctx, training=True)
    print(f"Input: {ctx.shape} → Augmented: {aug_ctx.shape}")
    print(f"Noise buckets: {buckets.tolist()}")

    enc = SimpleEncoder()
    x = torch.randn(2, 3, 64, 64)
    z = enc.encode(x)
    x_rec = enc.decode(z)
    print(f"Frame: {x.shape} → Latent: {z.shape} → Reconstructed: {x_rec.shape}")
    print("✅ Noise augmentation + encoder OK")
