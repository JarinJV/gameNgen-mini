"""
diffusion/ddim.py
DDIM sampler for fast inference.

The paper uses just 4 DDIM steps at inference time and achieves
quality on par with 20+ steps. This is key to real-time performance.

Reference: Song et al. 2022 "Denoising Diffusion Implicit Models"
"""

import torch
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


def make_linear_schedule(n_steps=config.DIFFUSION_TIMESTEPS,
                          beta_start=config.BETA_START,
                          beta_end=config.BETA_END):
    """Linear beta schedule — same as Stable Diffusion (paper reference)."""
    betas = torch.linspace(beta_start, beta_end, n_steps)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas_cumprod


class DDIMScheduler:
    """
    DDIM noise scheduler with v-parameterization.

    Paper: "we train the model to minimize the diffusion loss with
    velocity parameterization" (Salimans & Ho, 2022)
    """

    def __init__(self, n_train_steps=config.DIFFUSION_TIMESTEPS):
        self.n_train_steps = n_train_steps
        betas, alphas_cumprod = make_linear_schedule(n_train_steps)
        self.register(betas, alphas_cumprod)

    def register(self, betas, alphas_cumprod):
        self.betas = betas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = alphas_cumprod.sqrt()
        self.sqrt_one_minus_alphas_cumprod = (1 - alphas_cumprod).sqrt()

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        return self

    def q_sample(self, x0, t, noise=None):
        """
        Forward diffusion: add noise to x0 at timestep t.
        x_t = sqrt(ᾱ_t) * x0 + sqrt(1 - ᾱ_t) * ε
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_a = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_1a = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_a * x0 + sqrt_1a * noise, noise

    def get_v_target(self, x0, noise, t):
        """
        Velocity parameterization target:
        v = sqrt(ᾱ_t) * ε - sqrt(1 - ᾱ_t) * x0
        """
        sqrt_a = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_1a = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_a * noise - sqrt_1a * x0

    def v_to_x0(self, v_pred, x_t, t):
        """Recover x0 from v prediction."""
        sqrt_a = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_1a = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_a * x_t - sqrt_1a * v_pred

    @torch.no_grad()
    def ddim_sample(self, model_fn, shape, n_steps=config.DDIM_STEPS,
                    context=None, noise_aug_level=None, cfg_scale=config.CFG_SCALE,
                    device="cpu"):
        """
        DDIM sampling — 4 steps matches the paper's real-time setting.

        model_fn: callable(x_t, t, context, noise_aug_level) → v_pred
        context: (B, L, D) action embeddings
        cfg_scale: classifier-free guidance scale (paper uses 1.5)
        """
        B = shape[0]

        # Build DDIM timestep schedule (evenly spaced)
        step_size = self.n_train_steps // n_steps
        timesteps = list(range(self.n_train_steps - 1, 0, -step_size))[:n_steps]
        timesteps = sorted(timesteps, reverse=True)

        # Start from pure noise
        x_t = torch.randn(shape, device=device)

        for i, t_val in enumerate(timesteps):
            t = torch.full((B,), t_val, device=device, dtype=torch.long)
            t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0

            # Classifier-free guidance: run model with and without context
            if cfg_scale > 1.0 and context is not None:
                # Unconditional: null context
                null_ctx = torch.zeros_like(context)
                v_uncond = model_fn(x_t, t, null_ctx, noise_aug_level)
                v_cond = model_fn(x_t, t, context, noise_aug_level)
                v_pred = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v_pred = model_fn(x_t, t, context, noise_aug_level)

            # Recover x0 estimate
            x0_pred = self.v_to_x0(v_pred, x_t, t)
            x0_pred = x0_pred.clamp(-1, 1)

            # DDIM step
            a_t = self.alphas_cumprod[t_val]
            a_prev = self.alphas_cumprod[t_prev] if t_prev > 0 else torch.tensor(1.0)
            eps_pred = (x_t - a_t.sqrt() * x0_pred) / (1 - a_t).sqrt()
            x_t = a_prev.sqrt() * x0_pred + (1 - a_prev).sqrt() * eps_pred

        return x_t


if __name__ == "__main__":
    sched = DDIMScheduler()
    x0 = torch.randn(2, 4, 16, 16)
    t = torch.randint(0, 1000, (2,))
    xt, noise = sched.q_sample(x0, t)
    v_target = sched.get_v_target(x0, noise, t)
    x0_rec = sched.v_to_x0(v_target, xt, t)
    err = (x0_rec - x0).abs().mean()
    print(f"V-parameterization reconstruction error: {err:.6f} (should be ~0)")
    print("✅ DDIM Scheduler OK")
