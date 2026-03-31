"""
diffusion/model.py
Full GameNGen model: encoder + U-Net denoiser + action embedding + noise augmentation.

This is the core Phase 2 model. It takes:
  - A context of past frames and actions
  - A noisy current frame latent
And predicts the denoised current frame (v-parameterization).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from diffusion.unet import GameNGenUNet
from diffusion.noise_aug import SimpleEncoder, NoiseAugmentation
from diffusion.ddim import DDIMScheduler


class ActionEmbedding(nn.Module):
    """
    Embeds discrete actions into token vectors for cross-attention conditioning.
    Paper: "we simply learn an embedding from each action into a single token"
    """

    def __init__(self, num_actions=config.NUM_ACTIONS,
                 embed_dim=config.ACTION_EMBED_DIM):
        super().__init__()
        self.embedding = nn.Embedding(num_actions + 1, embed_dim)  # +1 for null/mask
        self.null_token = num_actions  # Index for null action (CFG)

    def forward(self, actions):
        """
        actions: (B, L) int tensor — sequence of past actions
        Returns: (B, L, embed_dim) action embeddings
        """
        return self.embedding(actions)

    def null_embedding(self, B, L, device):
        """Returns null action embedding for classifier-free guidance."""
        null = torch.full((B, L), self.null_token, dtype=torch.long, device=device)
        return self.embedding(null)


class GameNGenModel(nn.Module):
    """
    Full GameNGen diffusion model.

    Forward pass (training):
        1. Encode all frames (context + current) to latents
        2. Apply noise augmentation to context latents
        3. Sample diffusion timestep, add noise to current frame latent
        4. Concatenate noisy current + context latents on channel dim
        5. Embed action sequence
        6. Run U-Net denoiser → v-prediction
        7. Compute v-parameterization loss

    Inference:
        - Run DDIM sampler with 4 steps
        - Feed output back as next context frame (autoregressive)
    """

    def __init__(self, num_actions=config.NUM_ACTIONS):
        super().__init__()
        self.encoder = SimpleEncoder()
        self.action_emb = ActionEmbedding(num_actions)
        self.noise_aug = NoiseAugmentation()
        self.scheduler = DDIMScheduler()

        # U-Net input channels:
        # noisy current frame (LATENT_CHANNELS) +
        # context frames (CONTEXT_LENGTH * LATENT_CHANNELS)
        in_ch = config.LATENT_CHANNELS * (1 + config.CONTEXT_LENGTH)
        self.unet = GameNGenUNet(
            in_channels=in_ch,
            out_channels=config.LATENT_CHANNELS,
        )

    def encode_frames(self, frames):
        """
        frames: (B, L, H, W, C) or (B, L, C, H, W) float in [0,1]
        Returns: (B, L, C_lat, H_lat, W_lat)
        """
        if frames.dim() == 5 and frames.shape[-1] == 3:
            # HWC → CHW
            frames = frames.permute(0, 1, 4, 2, 3)
        B, L, C, H, W = frames.shape
        flat = frames.reshape(B * L, C, H, W)
        latents = self.encoder.encode(flat)
        return latents.reshape(B, L, *latents.shape[1:])

    def decode_latents(self, latents):
        """latents: (B, C_lat, H_lat, W_lat) → (B, 3, H, W) in [0,1]"""
        return self.encoder.decode(latents)

    def forward(self, context_frames, context_actions, target_frame, training=True):
        """
        Training forward pass.

        context_frames:  (B, L, H, W, C) — past frames in [0,1]
        context_actions: (B, L) int — past actions
        target_frame:    (B, H, W, C) — next frame to predict

        Returns: loss scalar
        """
        B, L = context_actions.shape
        device = context_frames.device

        # 1. Encode all frames
        ctx_latents = self.encode_frames(context_frames)          # (B, L, C_lat, H, W)
        tgt = target_frame.permute(0, 3, 1, 2)                   # (B, 3, H, W)
        tgt_latent = self.encoder.encode(tgt)                     # (B, C_lat, H, W)

        # 2. Noise augmentation on context (paper's key trick)
        ctx_aug, noise_bucket = self.noise_aug.augment(ctx_latents, training=training)
        noise_bucket = noise_bucket.to(device)

        # 3. Sample timestep and add noise to target latent
        t = torch.randint(0, config.DIFFUSION_TIMESTEPS, (B,), device=device)
        xt, noise = self.scheduler.q_sample(tgt_latent, t)

        # 4. Concatenate noisy target + augmented context on channels
        ctx_flat = ctx_aug.reshape(B, -1, *ctx_aug.shape[3:])    # (B, L*C_lat, H, W)
        unet_input = torch.cat([xt, ctx_flat], dim=1)             # (B, (L+1)*C_lat, H, W)

        # 5. Embed actions
        act_emb = self.action_emb(context_actions.to(device))     # (B, L, D)

        # 6. U-Net forward → v-prediction
        v_pred = self.unet(unet_input, t, act_emb, noise_bucket)

        # 7. V-parameterization loss (paper eq. 1)
        v_target = self.scheduler.get_v_target(tgt_latent, noise, t)
        loss = F.mse_loss(v_pred, v_target)

        return loss

    @torch.no_grad()
    def generate_next_frame(self, context_frames, context_actions,
                            n_steps=config.DDIM_STEPS,
                            cfg_scale=config.CFG_SCALE):
        """
        Autoregressive inference: generate next frame given context.

        context_frames:  (B, L, H, W, C) — past frames
        context_actions: (B, L) int — past actions

        Returns: (B, 3, H, W) predicted next frame in [0,1]
        """
        B, L = context_actions.shape
        device = next(self.parameters()).device
        self.scheduler.to(device)

        # Encode context
        ctx_latents = self.encode_frames(context_frames.to(device))
        ctx_aug, noise_bucket = self.noise_aug.augment(ctx_latents, training=False)
        noise_bucket = noise_bucket.to(device)
        ctx_flat = ctx_aug.reshape(B, -1, *ctx_aug.shape[3:])

        # Embed actions
        act_emb = self.action_emb(context_actions.to(device))

        latent_shape = (B, config.LATENT_CHANNELS, config.LATENT_SIZE, config.LATENT_SIZE)

        # Define model function for DDIM sampler
        def model_fn(x_t, t, ctx_emb, noise_aug_lvl):
            inp = torch.cat([x_t, ctx_flat], dim=1)
            return self.unet(inp, t, ctx_emb, noise_aug_lvl)

        # DDIM sampling (4 steps → real-time)
        latent = self.scheduler.ddim_sample(
            model_fn=model_fn,
            shape=latent_shape,
            n_steps=n_steps,
            context=act_emb,
            noise_aug_level=noise_bucket,
            cfg_scale=cfg_scale,
            device=device,
        )

        # Decode to pixels
        frame = self.decode_latents(latent)
        return frame.clamp(0, 1)

    def save(self, path):
        torch.save(self.state_dict(), path)
        print(f"Model saved → {path}")

    def load(self, path, device="cpu"):
        self.load_state_dict(torch.load(path, map_location=device))
        print(f"Model loaded ← {path}")


if __name__ == "__main__":
    model = GameNGenModel(num_actions=2)
    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Total parameters: {total:.2f}M")

    B, L = 2, config.CONTEXT_LENGTH
    H, W = config.IMAGE_SIZE, config.IMAGE_SIZE

    ctx_frames = torch.rand(B, L, H, W, 3)
    ctx_actions = torch.randint(0, 2, (B, L))
    tgt_frame = torch.rand(B, H, W, 3)

    loss = model(ctx_frames, ctx_actions, tgt_frame, training=True)
    print(f"Training loss: {loss.item():.4f}")

    pred = model.generate_next_frame(ctx_frames, ctx_actions, n_steps=2)
    print(f"Generated frame: {pred.shape}")
    print("✅ GameNGen Model OK")
