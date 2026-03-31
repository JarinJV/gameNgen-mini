"""
train_diffusion.py
Phase 2: Train the GameNGen diffusion model on recorded trajectories.

Paper: "a diffusion model is trained to produce the next frame,
conditioned on the sequence of past frames and actions."

Key techniques implemented:
- V-parameterization loss (Salimans & Ho, 2022)
- Noise augmentation on context frames (anti-drift)
- Context dropout for classifier-free guidance
- Teacher-forcing objective during training
"""

import os
import sys
import time
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
import config
from diffusion.model import GameNGenModel
from data.trajectory_dataset import TrajectoryDataset


def psnr(pred, target):
    """Peak Signal-to-Noise Ratio — paper's primary image quality metric."""
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return float("inf")
    return 20 * torch.log10(torch.tensor(1.0) / torch.sqrt(mse)).item()


def train_epoch(model, loader, optimizer, device, epoch):
    """One training epoch."""
    model.train()
    total_loss = 0
    total_psnr = 0
    n_batches = 0
    start = time.time()

    for batch_idx, batch in enumerate(loader):
        ctx_frames = batch["context_frames"].to(device)    # (B, L, H, W, 3)
        ctx_actions = batch["context_actions"].to(device)  # (B, L)
        tgt_frame = batch["target_frame"].to(device)       # (B, H, W, 3)

        # Context dropout for CFG (paper uses p=0.1)
        if torch.rand(1).item() < config.CONTEXT_DROPOUT_PROB:
            ctx_actions = torch.zeros_like(ctx_actions)

        # Forward pass + loss
        loss = model(ctx_frames, ctx_actions, tgt_frame, training=True)

        # Quick PSNR estimate via reconstruction (every 10 batches)
        if batch_idx % 10 == 0:
            with torch.no_grad():
                pred = model.generate_next_frame(
                    ctx_frames[:2], ctx_actions[:2], n_steps=2
                )
                tgt_chw = tgt_frame[:2].permute(0, 3, 1, 2)
                p = psnr(pred, tgt_chw)
                total_psnr += p

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if (batch_idx + 1) % 20 == 0:
            elapsed = time.time() - start
            print(f"  Epoch {epoch:3d} | Batch {batch_idx+1:4d}/{len(loader)} | "
                  f"Loss {total_loss/n_batches:.4f} | "
                  f"PSNR ~{total_psnr/max(1, n_batches//10):.1f} dB | "
                  f"{elapsed:.0f}s")

    return total_loss / n_batches, total_psnr / max(1, n_batches // 10)


@torch.no_grad()
def evaluate(model, loader, device, n_batches=10):
    """Evaluate model quality on held-out data."""
    model.eval()
    total_psnr = 0
    total_loss = 0
    count = 0

    for i, batch in enumerate(loader):
        if i >= n_batches:
            break

        ctx_frames = batch["context_frames"].to(device)
        ctx_actions = batch["context_actions"].to(device)
        tgt_frame = batch["target_frame"].to(device)

        # Loss
        loss = model(ctx_frames, ctx_actions, tgt_frame, training=False)
        total_loss += loss.item()

        # PSNR via DDIM generation
        pred = model.generate_next_frame(ctx_frames, ctx_actions, n_steps=config.DDIM_STEPS)
        tgt_chw = tgt_frame.permute(0, 3, 1, 2)
        total_psnr += psnr(pred, tgt_chw)
        count += 1

    return total_loss / count, total_psnr / count


def save_sample_images(model, loader, device, epoch, out_dir=config.SAMPLES_DIR):
    """Save sample predictions vs ground truth for visual inspection."""
    os.makedirs(out_dir, exist_ok=True)
    model.eval()

    batch = next(iter(loader))
    ctx_frames = batch["context_frames"][:4].to(device)
    ctx_actions = batch["context_actions"][:4].to(device)
    tgt_frame = batch["target_frame"][:4]

    with torch.no_grad():
        pred = model.generate_next_frame(ctx_frames, ctx_actions, n_steps=config.DDIM_STEPS)
        pred = pred.cpu().permute(0, 2, 3, 1).numpy()  # (B, H, W, 3)

    tgt_np = tgt_frame.numpy()  # (B, H, W, 3)

    from PIL import Image as PILImage
    import numpy as np

    for i in range(min(4, len(pred))):
        # Side-by-side: context last frame | prediction | ground truth
        last_ctx = ctx_frames[i, -1].cpu().numpy()  # (H, W, 3)
        p = np.clip(pred[i], 0, 1)
        t = np.clip(tgt_np[i], 0, 1)

        combined = np.concatenate([last_ctx, p, t], axis=1)
        img = PILImage.fromarray((combined * 255).astype(np.uint8))
        path = os.path.join(out_dir, f"epoch{epoch:03d}_sample{i}.png")
        img.save(path)

    print(f"  Saved samples to {out_dir}/epoch{epoch:03d}_*.png")


def main():
    print("=" * 60)
    print("🎮 PHASE 2: Training GameNGen Diffusion Model")
    print("=" * 60)

    # Load metadata from Phase 1
    meta_path = os.path.join(config.CHECKPOINT_DIR, "meta.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        num_actions = meta["num_actions"]
        print(f"Loaded meta: {meta}")
    else:
        num_actions = config.NUM_ACTIONS
        print(f"No meta found, using default num_actions={num_actions}")

    # Check trajectories exist
    if not os.path.exists(config.TRAJECTORIES_PATH):
        print(f"❌ No trajectories at {config.TRAJECTORIES_PATH}")
        print("   Run: python train_agent.py first!")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    print(f"Context length: {config.CONTEXT_LENGTH} frames")
    print(f"Image size: {config.IMAGE_SIZE}×{config.IMAGE_SIZE}")
    print(f"DDIM steps: {config.DDIM_STEPS} (matches paper!)")
    print(f"Noise aug max: {config.NOISE_AUG_MAX} (matches paper!)")
    print(f"CFG scale: {config.CFG_SCALE} (matches paper!)")

    # Build dataset + split
    full_dataset = TrajectoryDataset()
    n = len(full_dataset)
    n_val = max(1, int(0.05 * n))
    n_train = n - n_val
    train_set, val_set = torch.utils.data.random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_set, batch_size=config.DIFFUSION_BATCH_SIZE,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=config.DIFFUSION_BATCH_SIZE,
                            shuffle=False, num_workers=0)

    print(f"\nTrain windows: {len(train_set):,} | Val windows: {len(val_set):,}")
    print(f"Batches per epoch: {len(train_loader)}")

    # Build model
    model = GameNGenModel(num_actions=num_actions).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {total_params:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.DIFFUSION_LR,
        weight_decay=0.0  # Paper: "without weight decay"
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.DIFFUSION_EPOCHS
    )

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.SAMPLES_DIR, exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "val_psnr": []}
    best_val_loss = float("inf")

    print(f"\n🚀 Starting training for {config.DIFFUSION_EPOCHS} epochs...")
    print("-" * 60)

    for epoch in range(1, config.DIFFUSION_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_psnr = train_epoch(model, train_loader, optimizer, device, epoch)
        val_loss, val_psnr = evaluate(model, val_loader, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)

        elapsed = time.time() - t0
        print(f"\n📈 Epoch {epoch:3d}/{config.DIFFUSION_EPOCHS} | "
              f"Train loss: {train_loss:.4f} | "
              f"Val loss: {val_loss:.4f} | "
              f"Val PSNR: {val_psnr:.2f} dB | "
              f"{elapsed:.0f}s\n")

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(os.path.join(config.CHECKPOINT_DIR, "best_model.pt"))
            print(f"  💾 New best model (val_loss={val_loss:.4f})")

        # Periodic checkpoints
        if epoch % config.CHECKPOINT_EVERY == 0:
            model.save(os.path.join(config.CHECKPOINT_DIR, f"model_epoch{epoch:03d}.pt"))
            save_sample_images(model, val_loader, device, epoch)

    # Save final model
    model.save(os.path.join(config.CHECKPOINT_DIR, "final_model.pt"))

    # Save training history
    import json
    with open(os.path.join(config.CHECKPOINT_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print(f"   Best val loss: {best_val_loss:.4f}")
    print(f"   Final PSNR:    {history['val_psnr'][-1]:.2f} dB")
    print(f"   Models saved → {config.CHECKPOINT_DIR}/")
    print(f"   Samples saved → {config.SAMPLES_DIR}/")
    print(f"\n➡️  Next: Run  python play.py")


if __name__ == "__main__":
    main()
