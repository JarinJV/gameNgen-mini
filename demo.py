"""
demo.py  —  GameNGen Mini: CPU-friendly end-to-end demo
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Runs the FULL two-phase pipeline from scratch on your laptop:
  Phase 1 (~3 min): Train PPO agent on CartPole, record frame trajectories
  Phase 2 (~7 min): Train tiny diffusion model to predict next frames
  Inference:        Autoregressive neural game loop + visual report

Total: ~10-15 minutes on CPU. No GPU needed.

Usage:
  python demo.py                  # Full run
  python demo.py --quick          # Tiny run (~3 min, lower quality)
  python demo.py --phase2-only    # Skip agent training (needs data/trajectories.pkl)
"""

import os, sys, time, pickle, argparse, json
import numpy as np
import torch
import torch.nn.functional as F
from collections import deque
from PIL import Image

# ── tiny overrides so this runs fast on CPU ──────────────────────────────────
QUICK_OVERRIDES = dict(
    AGENT_TIMESTEPS   = 8_000,
    TRAJECTORY_EPISODES = 80,
    CONTEXT_LENGTH    = 4,
    UNET_BASE_CHANNELS = 32,
    UNET_CHANNEL_MULTS = (1, 2),
    DIFFUSION_EPOCHS  = 10,
    DIFFUSION_BATCH_SIZE = 16,
)
FULL_OVERRIDES = dict(
    AGENT_TIMESTEPS   = 25_000,
    TRAJECTORY_EPISODES = 200,
    CONTEXT_LENGTH    = 8,
    UNET_BASE_CHANNELS = 48,
    UNET_CHANNEL_MULTS = (1, 2, 4),
    DIFFUSION_EPOCHS  = 20,
    DIFFUSION_BATCH_SIZE = 24,
)

def apply_overrides(cfg, overrides):
    for k, v in overrides.items():
        setattr(cfg, k, v)

# ─────────────────────────────────────────────────────────────────────────────

def banner(title):
    w = 60
    print("\n" + "═"*w)
    print(f"  {title}")
    print("═"*w)


# ── Phase 1 ──────────────────────────────────────────────────────────────────

def phase1_collect_data(cfg):
    """Train PPO agent + record frame trajectories."""
    banner("PHASE 1 · Train RL Agent & Collect Trajectories")
    from agent.env_wrapper import make_env
    from agent.ppo_agent import PPOAgent, ActorCritic

    env = make_env()
    num_actions = env.action_space.n
    cfg.NUM_ACTIONS = num_actions
    print(f"  Env: {cfg.ENV_NAME}  |  Actions: {num_actions}  |  Frame: {cfg.IMAGE_SIZE}×{cfg.IMAGE_SIZE}")
    print(f"  PPO steps: {cfg.AGENT_TIMESTEPS:,}  |  Recording all skill levels\n")

    agent = PPOAgent(num_actions=num_actions)
    all_trajectories = []

    # Random warmup trajectories (gives diverse training data)
    print("  [1/3] Collecting random trajectories…")
    for _ in range(30):
        frame, _ = env.reset()
        frames, actions = [], []
        done = False
        while not done:
            frames.append((frame * 255).astype(np.uint8))
            a = env.action_space.sample()
            actions.append(a)
            frame, _, t, tr, _ = env.step(a)
            done = t or tr
        all_trajectories.append({"frames": frames, "actions": actions})

    # PPO training loop — record every few episodes
    print(f"  [2/3] PPO training for {cfg.AGENT_TIMESTEPS:,} steps…")
    total_steps = 0
    update = 0
    t0 = time.time()
    while total_steps < cfg.AGENT_TIMESTEPS:
        buf, last_val, ep_rews = agent.collect_rollout(env, n_steps=min(256, cfg.AGENT_N_STEPS))
        agent.update(buf, n_epochs=4, batch_size=32)
        total_steps += len(buf.frames)
        update += 1

        # Record a snapshot episode
        frame, _ = env.reset()
        frames, actions = [], []
        done = False
        while not done:
            frames.append((frame * 255).astype(np.uint8))
            ft = torch.FloatTensor(frame).unsqueeze(0)
            with torch.no_grad():
                a, _, _ = agent.model.get_action(ft)
            actions.append(a)
            frame, _, t, tr, _ = env.step(a)
            done = t or tr
        all_trajectories.append({"frames": frames, "actions": actions})

        if update % 5 == 0:
            rew = np.mean(ep_rews) if ep_rews else 0
            pct = 100 * total_steps / cfg.AGENT_TIMESTEPS
            elapsed = time.time() - t0
            print(f"    step {total_steps:6,}/{cfg.AGENT_TIMESTEPS:,}  "
                  f"({pct:.0f}%)  reward={rew:6.1f}  "
                  f"trajs={len(all_trajectories)}  {elapsed:.0f}s")

    env.close()

    # Extra episodes with trained agent
    print(f"\n  [3/3] Recording {cfg.TRAJECTORY_EPISODES} post-training episodes…")
    env2 = make_env()
    for ep in range(cfg.TRAJECTORY_EPISODES):
        frame, _ = env2.reset()
        frames, actions = [], []
        done = False
        while not done:
            frames.append((frame * 255).astype(np.uint8))
            ft = torch.FloatTensor(frame).unsqueeze(0)
            with torch.no_grad():
                a, _, _ = agent.model.get_action(ft)
            actions.append(a)
            frame, _, t, tr, _ = env2.step(a)
            done = t or tr
        all_trajectories.append({"frames": frames, "actions": actions})
        if (ep+1) % 50 == 0:
            print(f"    episode {ep+1}/{cfg.TRAJECTORY_EPISODES}")
    env2.close()

    os.makedirs("data", exist_ok=True)
    with open(cfg.TRAJECTORIES_PATH, "wb") as f:
        pickle.dump(all_trajectories, f)

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    agent.save(os.path.join(cfg.CHECKPOINT_DIR, "agent.pt"))
    with open(os.path.join(cfg.CHECKPOINT_DIR, "meta.pkl"), "wb") as f:
        pickle.dump({"num_actions": num_actions, "env_name": cfg.ENV_NAME}, f)

    total_frames = sum(len(t["frames"]) for t in all_trajectories)
    print(f"\n  ✅ Phase 1 done: {len(all_trajectories)} trajectories, "
          f"{total_frames:,} frames saved\n")
    return num_actions


# ── Phase 2 ──────────────────────────────────────────────────────────────────

def phase2_train_diffusion(cfg, num_actions):
    """Train the diffusion model on recorded trajectories."""
    banner("PHASE 2 · Train Diffusion Model (Neural Game Engine)")
    from diffusion.model import GameNGenModel
    from data.trajectory_dataset import TrajectoryDataset
    from torch.utils.data import DataLoader

    device = "cpu"
    print(f"  Context: {cfg.CONTEXT_LENGTH} frames  |  "
          f"DDIM steps: {cfg.DDIM_STEPS}  |  "
          f"Noise aug max: {cfg.NOISE_AUG_MAX}")

    dataset = TrajectoryDataset()
    n = len(dataset)
    n_val = max(1, int(0.05 * n))
    train_set, val_set = torch.utils.data.random_split(
        dataset, [n - n_val, n_val],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_set, batch_size=cfg.DIFFUSION_BATCH_SIZE,
                              shuffle=True, num_workers=0, drop_last=True)
    val_loader   = DataLoader(val_set,   batch_size=cfg.DIFFUSION_BATCH_SIZE,
                              shuffle=False, num_workers=0)
    print(f"  Dataset: {len(train_set):,} train windows | {len(val_set):,} val | "
          f"{len(train_loader)} batches/epoch\n")

    model = GameNGenModel(num_actions=num_actions).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model params: {total_params:.2f}M  (paper: ~700M via SD v1.4)\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.DIFFUSION_LR, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.DIFFUSION_EPOCHS)

    history = {"train_loss": [], "val_loss": [], "val_psnr": []}
    best_val = float("inf")
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(cfg.SAMPLES_DIR, exist_ok=True)

    for epoch in range(1, cfg.DIFFUSION_EPOCHS + 1):
        model.train()
        epoch_loss = 0
        t0 = time.time()

        for batch in train_loader:
            ctx_f = batch["context_frames"].to(device)
            ctx_a = batch["context_actions"].to(device)
            tgt_f = batch["target_frame"].to(device)
            if torch.rand(1).item() < cfg.CONTEXT_DROPOUT_PROB:
                ctx_a = torch.zeros_like(ctx_a)
            loss = model(ctx_f, ctx_a, tgt_f, training=True)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()

        # Validation PSNR
        model.eval()
        val_loss = val_psnr = 0
        n_eval = 0
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= 5: break
                ctx_f = batch["context_frames"].to(device)
                ctx_a = batch["context_actions"].to(device)
                tgt_f = batch["target_frame"].to(device)
                val_loss += model(ctx_f, ctx_a, tgt_f, training=False).item()
                pred = model.generate_next_frame(ctx_f, ctx_a, n_steps=cfg.DDIM_STEPS)
                tgt_chw = tgt_f.permute(0, 3, 1, 2)
                mse = F.mse_loss(pred, tgt_chw)
                val_psnr += (20 * torch.log10(torch.tensor(1.0) / mse.sqrt())).item()
                n_eval += 1

        val_loss /= max(n_eval, 1)
        val_psnr /= max(n_eval, 1)
        train_loss = epoch_loss / len(train_loader)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)

        elapsed = time.time() - t0
        print(f"  Epoch {epoch:3d}/{cfg.DIFFUSION_EPOCHS}  "
              f"loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"PSNR={val_psnr:.1f}dB  {elapsed:.0f}s")

        if val_loss < best_val:
            best_val = val_loss
            model.save(os.path.join(cfg.CHECKPOINT_DIR, "best_model.pt"))

        # Save sample images every 5 epochs
        if epoch % 5 == 0:
            _save_samples(model, val_loader, device, epoch, cfg)

    model.save(os.path.join(cfg.CHECKPOINT_DIR, "final_model.pt"))
    with open(os.path.join(cfg.CHECKPOINT_DIR, "history.json"), "w") as f:
        json.dump(history, f)

    print(f"\n  ✅ Phase 2 done — best PSNR: {max(history['val_psnr']):.1f} dB\n")
    return model, history


def _save_samples(model, loader, device, epoch, cfg):
    """Save context|generated|groundtruth strips."""
    model.eval()
    batch = next(iter(loader))
    n = min(4, len(batch["context_frames"]))
    ctx_f = batch["context_frames"][:n].to(device)
    ctx_a = batch["context_actions"][:n].to(device)
    tgt_f = batch["target_frame"][:n].numpy()
    with torch.no_grad():
        pred = model.generate_next_frame(ctx_f, ctx_a, n_steps=cfg.DDIM_STEPS)
        pred = pred.cpu().permute(0, 2, 3, 1).numpy()
    H, W = cfg.IMAGE_SIZE, cfg.IMAGE_SIZE
    strip = np.zeros((H * n, W * 3, 3), dtype=np.uint8)
    for i in range(n):
        last_ctx = (ctx_f[i, -1].cpu().numpy() * 255).astype(np.uint8)
        gen_     = (np.clip(pred[i], 0, 1) * 255).astype(np.uint8)
        gt_      = (np.clip(tgt_f[i], 0, 1) * 255).astype(np.uint8)
        strip[i*H:(i+1)*H, :W] = last_ctx
        strip[i*H:(i+1)*H, W:2*W] = gen_
        strip[i*H:(i+1)*H, 2*W:] = gt_
    Image.fromarray(strip).save(
        os.path.join(cfg.SAMPLES_DIR, f"epoch{epoch:03d}_sample0.png"))


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(cfg, model, num_actions, n_frames=120):
    """Autoregressive neural game loop."""
    banner("INFERENCE · Autoregressive Neural Game Engine")
    from agent.env_wrapper import make_env

    device = "cpu"
    model.eval()

    # Get initial frames from real env to prime the context buffer
    env = make_env()
    frame, _ = env.reset()
    frame_buf  = deque(maxlen=cfg.CONTEXT_LENGTH)
    action_buf = deque(maxlen=cfg.CONTEXT_LENGTH)

    # Real env runs in parallel so we can compute PSNR
    real_frame = frame.copy()
    for _ in range(cfg.CONTEXT_LENGTH):
        frame_buf.append(frame.copy())
        action_buf.append(0)

    generated, psnr_vals, timings = [], [], []
    print(f"  Generating {n_frames} frames autoregressively "
          f"(DDIM={cfg.DDIM_STEPS} steps = paper's real-time setting)…\n")

    for step in range(n_frames):
        t0 = time.time()
        ctx_f = torch.FloatTensor(np.stack(list(frame_buf))).unsqueeze(0)
        ctx_a = torch.LongTensor(np.array(list(action_buf))).unsqueeze(0)

        with torch.no_grad():
            gen = model.generate_next_frame(ctx_f, ctx_a, n_steps=cfg.DDIM_STEPS)
        gen_np = gen[0].cpu().permute(1,2,0).numpy()
        gen_np = np.clip(gen_np, 0, 1)

        # Action: pick 0 or 1 alternating (simple demo policy)
        action = step % num_actions
        frame_buf.append(gen_np.copy())
        action_buf.append(action)

        elapsed = time.time() - t0
        timings.append(elapsed)

        # PSNR vs real game
        mse = np.mean((gen_np - np.clip(real_frame, 0, 1))**2)
        if mse > 0:
            psnr_vals.append(20 * np.log10(1.0 / np.sqrt(mse)))
        real_frame, _, t, tr, _ = env.step(action)
        if t or tr:
            real_frame, _ = env.reset()

        generated.append((gen_np * 255).astype(np.uint8))
        if (step+1) % 20 == 0:
            fps = 1.0 / np.mean(timings[-20:])
            p   = np.mean(psnr_vals[-20:]) if psnr_vals else 0
            print(f"  Frame {step+1:4d}/{n_frames}  "
                  f"FPS={fps:.1f}  PSNR={p:.1f} dB")

    env.close()

    avg_fps  = 1.0 / np.mean(timings)
    avg_psnr = np.mean(psnr_vals) if psnr_vals else 0
    print(f"\n  ✅ Inference done")
    print(f"     Avg FPS  : {avg_fps:.1f}  (paper: 20 FPS on TPU-v5)")
    print(f"     Avg PSNR : {avg_psnr:.1f} dB  (paper: 29.4 dB on DOOM/TPU)")

    # Save GIF
    os.makedirs(cfg.SAMPLES_DIR, exist_ok=True)
    gif_path = os.path.join(cfg.SAMPLES_DIR, "neural_game.gif")
    try:
        import imageio
        imageio.mimsave(gif_path, generated[:80], fps=8, loop=0)
        print(f"     GIF saved : {gif_path}")
    except ImportError:
        fdir = os.path.join(cfg.SAMPLES_DIR, "frames")
        os.makedirs(fdir, exist_ok=True)
        for i, f in enumerate(generated[:40]):
            Image.fromarray(f).save(os.path.join(fdir, f"frame_{i:04d}.png"))
        print(f"     Frames saved: {fdir}/")

    # Save PSNR for visualize.py
    with open(os.path.join(cfg.SAMPLES_DIR, "psnr_autoregressive.json"), "w") as f:
        json.dump({"psnr": psnr_vals, "fps": timings}, f)

    return generated, psnr_vals


# ── Report ────────────────────────────────────────────────────────────────────

def print_final_report(history, psnr_vals, cfg):
    banner("RESULTS SUMMARY")
    best_psnr = max(history["val_psnr"]) if history["val_psnr"] else 0
    final_loss = history["val_loss"][-1] if history["val_loss"] else 0
    avg_inf_psnr = np.mean(psnr_vals) if psnr_vals else 0

    print(f"""
  ┌─────────────────────────────────────────────────────┐
  │            GameNGen Mini · Results                  │
  ├─────────────────────────────────────────────────────┤
  │  Best val PSNR   : {best_psnr:5.1f} dB  (paper: 29.4 dB) │
  │  Final val loss  : {final_loss:.4f}                      │
  │  Inference PSNR  : {avg_inf_psnr:5.1f} dB  (autoregressive)  │
  │  Context length  : {cfg.CONTEXT_LENGTH} frames  (paper: 64)         │
  │  DDIM steps      : {cfg.DDIM_STEPS}  (paper: 4 = real-time)    │
  │  Image size      : {cfg.IMAGE_SIZE}×{cfg.IMAGE_SIZE}  (paper: 320×240)      │
  ├─────────────────────────────────────────────────────┤
  │  Outputs:                                           │
  │    samples/neural_game.gif   ← generated gameplay  │
  │    samples/epoch*_sample0.png ← pred vs ground truth│
  │    checkpoints/best_model.pt ← trained model       │
  │    checkpoints/history.json  ← training curves     │
  └─────────────────────────────────────────────────────┘

  Next steps:
    python play.py --record        # longer inference run
    python visualize.py            # all plots/charts
    # Edit config.py → increase CONTEXT_LENGTH, IMAGE_SIZE
    #   for higher quality (needs more RAM/time)
""")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick",       action="store_true",
                        help="Tiny run ~3 min (lower quality)")
    parser.add_argument("--phase2-only", action="store_true",
                        help="Skip Phase 1 (needs data/trajectories.pkl)")
    parser.add_argument("--frames",      type=int, default=120,
                        help="Frames to generate in inference demo")
    args = parser.parse_args()

    import config as cfg
    overrides = QUICK_OVERRIDES if args.quick else FULL_OVERRIDES
    apply_overrides(cfg, overrides)

    mode = "QUICK (~3 min)" if args.quick else "FULL (~15 min)"
    print(f"\n🎮  GameNGen Mini  —  {mode}  —  CPU demo")
    print(f"    Based on: 'Diffusion Models Are Real-Time Game Engines' (ICLR 2025)")
    print(f"    Env: {cfg.ENV_NAME}  |  Image: {cfg.IMAGE_SIZE}px  |  "
          f"Context: {cfg.CONTEXT_LENGTH}  |  DDIM: {cfg.DDIM_STEPS} steps\n")

    total_t0 = time.time()

    # Phase 1
    if not args.phase2_only:
        num_actions = phase1_collect_data(cfg)
    else:
        meta_path = os.path.join(cfg.CHECKPOINT_DIR, "meta.pkl")
        if os.path.exists(meta_path):
            with open(meta_path, "rb") as f:
                num_actions = pickle.load(f)["num_actions"]
        else:
            num_actions = cfg.NUM_ACTIONS

    # Phase 2
    model, history = phase2_train_diffusion(cfg, num_actions)

    # Inference
    generated, psnr_vals = run_inference(cfg, model, num_actions, n_frames=args.frames)

    # Report
    total_elapsed = time.time() - total_t0
    print(f"\n  Total time: {total_elapsed/60:.1f} minutes")
    print_final_report(history, psnr_vals, cfg)


if __name__ == "__main__":
    main()
