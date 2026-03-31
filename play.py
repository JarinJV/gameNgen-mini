"""
play.py
Interactive autoregressive inference — the neural network IS the game engine.

The model generates each next frame conditioned on:
  - The last CONTEXT_LENGTH generated frames (its own predictions)
  - The last CONTEXT_LENGTH actions (human/agent input)

This is the autoregressive game loop that replaces traditional game engines.

Usage:
  python play.py                    # Auto-play with agent
  python play.py --mode random      # Random actions
  python play.py --record           # Save video to samples/
"""

import os
import sys
import time
import argparse
import pickle
import numpy as np
import torch
from collections import deque
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import config
from diffusion.model import GameNGenModel
from agent.env_wrapper import make_env
from agent.ppo_agent import ActorCritic


def load_model(checkpoint_dir=config.CHECKPOINT_DIR, device="cpu"):
    """Load the trained diffusion model."""
    meta_path = os.path.join(checkpoint_dir, "meta.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        num_actions = meta["num_actions"]
    else:
        num_actions = config.NUM_ACTIONS

    model = GameNGenModel(num_actions=num_actions).to(device)

    best_path = os.path.join(checkpoint_dir, "best_model.pt")
    final_path = os.path.join(checkpoint_dir, "final_model.pt")

    if os.path.exists(best_path):
        model.load(best_path, device)
    elif os.path.exists(final_path):
        model.load(final_path, device)
    else:
        # Look for any epoch checkpoint
        import glob
        ckpts = sorted(glob.glob(os.path.join(checkpoint_dir, "model_epoch*.pt")))
        if ckpts:
            model.load(ckpts[-1], device)
        else:
            print("⚠️  No checkpoint found! Run train_diffusion.py first.")
            print("    Showing random outputs as demo...")

    model.eval()
    return model, num_actions


def load_agent(num_actions, checkpoint_dir=config.CHECKPOINT_DIR, device="cpu"):
    """Load the trained RL agent for auto-play."""
    agent_path = os.path.join(checkpoint_dir, "agent.pt")
    if os.path.exists(agent_path):
        agent = ActorCritic(num_actions)
        agent.load_state_dict(torch.load(agent_path, map_location=device))
        agent.eval()
        print(f"Loaded agent from {agent_path}")
        return agent
    return None


def run_autoregressive_game(model, num_actions, mode="agent", n_frames=200,
                             record=False, show_psnr=True):
    """
    The core autoregressive game loop.

    Paper: "Given a simulation distribution function q, the environment
    can be simulated by auto-regressively sampling observations."

    At each step:
    1. Choose an action (agent/random/human)
    2. Generate next frame: model(past_frames, past_actions) → next_frame
    3. Update context buffer with new frame
    4. Repeat
    """
    device = next(model.parameters()).device

    # Also run the real game in parallel to measure drift (if show_psnr)
    real_env = None
    if show_psnr:
        try:
            real_env = make_env()
            real_frame, _ = real_env.reset()
        except Exception:
            real_env = None

    # Load agent for auto-play
    agent_model = None
    if mode == "agent":
        agent_model = load_agent(num_actions, device=str(device))

    # Initialize context buffers with real frames from environment
    init_env = make_env()
    init_frame, _ = init_env.reset()

    frame_buffer = deque(maxlen=config.CONTEXT_LENGTH)
    action_buffer = deque(maxlen=config.CONTEXT_LENGTH)

    # Fill buffer with initial frames
    for _ in range(config.CONTEXT_LENGTH):
        frame_buffer.append(init_frame.copy())
        action_buffer.append(0)  # No-op

    init_env.close()

    generated_frames = []
    real_frames = []
    psnr_values = []
    fps_times = []

    print(f"\n🎮 Starting neural game engine ({mode} mode)")
    print(f"   Context length: {config.CONTEXT_LENGTH} frames")
    print(f"   DDIM steps: {config.DDIM_STEPS} (paper: 4 steps = 20 FPS)")
    print(f"   Generating {n_frames} frames...\n")

    for step in range(n_frames):
        t0 = time.time()

        # Get context tensors
        ctx_frames = np.stack(list(frame_buffer))          # (L, H, W, 3) float
        ctx_actions = np.array(list(action_buffer))        # (L,) int

        ctx_f = torch.FloatTensor(ctx_frames).unsqueeze(0)  # (1, L, H, W, 3)
        ctx_a = torch.LongTensor(ctx_actions).unsqueeze(0)  # (1, L)

        # Generate next frame — this is the entire "game engine"
        with torch.no_grad():
            gen_frame_t = model.generate_next_frame(ctx_f, ctx_a, n_steps=config.DDIM_STEPS)

        gen_frame = gen_frame_t[0].cpu().permute(1, 2, 0).numpy()  # (H, W, 3)
        gen_frame = np.clip(gen_frame, 0, 1)

        # Choose action for next step
        if mode == "agent" and agent_model is not None:
            frame_t = torch.FloatTensor(gen_frame).unsqueeze(0)
            with torch.no_grad():
                logits, _ = agent_model(frame_t)
                action = torch.argmax(logits, dim=-1).item()
        elif mode == "random":
            action = np.random.randint(0, num_actions)
        else:
            action = 0  # No-op

        # Update context
        frame_buffer.append(gen_frame.copy())
        action_buffer.append(action)

        # Track timing
        elapsed = time.time() - t0
        fps_times.append(elapsed)

        # Compare with real game (PSNR)
        if real_env is not None:
            real_frame_np = np.clip(real_frame, 0, 1)
            real_frames.append(real_frame_np.copy())

            mse = np.mean((gen_frame - real_frame_np) ** 2)
            if mse > 0:
                p = 20 * np.log10(1.0 / np.sqrt(mse))
                psnr_values.append(p)

            # Step real env with same action
            real_frame, _, terminated, truncated, _ = real_env.step(action)
            if terminated or truncated:
                real_frame, _ = real_env.reset()

        generated_frames.append((gen_frame * 255).astype(np.uint8))

        if (step + 1) % 20 == 0:
            avg_fps = 1.0 / np.mean(fps_times[-20:])
            psnr_str = f"PSNR: {np.mean(psnr_values[-20:]):.1f} dB | " if psnr_values else ""
            print(f"  Step {step+1:4d}/{n_frames} | {psnr_str}FPS: {avg_fps:.1f}")

    if real_env:
        real_env.close()

    # Summary statistics
    avg_fps = 1.0 / np.mean(fps_times)
    print(f"\n📊 Results:")
    print(f"  Generated frames: {len(generated_frames)}")
    print(f"  Average FPS: {avg_fps:.1f}")
    if psnr_values:
        print(f"  Average PSNR: {np.mean(psnr_values):.2f} ± {np.std(psnr_values):.2f} dB")
        print(f"  PSNR trend: Start={np.mean(psnr_values[:10]):.1f} → "
              f"End={np.mean(psnr_values[-10:]):.1f} dB")
        print(f"  (Higher PSNR = closer to real game; paper achieves ~29.4 dB)")

    # Save outputs
    os.makedirs(config.SAMPLES_DIR, exist_ok=True)

    if record and generated_frames:
        try:
            import imageio
            video_path = os.path.join(config.SAMPLES_DIR, "neural_game.gif")
            imageio.mimsave(video_path, generated_frames[:100], fps=10, loop=0)
            print(f"\n🎬 Saved GIF (first 100 frames) → {video_path}")
        except ImportError:
            # Fallback: save individual frames
            frames_dir = os.path.join(config.SAMPLES_DIR, "frames")
            os.makedirs(frames_dir, exist_ok=True)
            for i, f in enumerate(generated_frames[:50]):
                Image.fromarray(f).save(os.path.join(frames_dir, f"frame_{i:04d}.png"))
            print(f"🖼️  Saved {min(50, len(generated_frames))} frames → {frames_dir}/")

    # Save PSNR data for plotting
    if psnr_values:
        import json
        psnr_path = os.path.join(config.SAMPLES_DIR, "psnr_autoregressive.json")
        with open(psnr_path, "w") as f:
            json.dump({"psnr": psnr_values, "fps": fps_times}, f)
        print(f"📈 PSNR data saved → {psnr_path}")

    return generated_frames, psnr_values


def main():
    parser = argparse.ArgumentParser(description="GameNGen Mini — Neural Game Engine")
    parser.add_argument("--mode", choices=["agent", "random"], default="agent",
                        help="Action selection mode")
    parser.add_argument("--frames", type=int, default=200,
                        help="Number of frames to generate")
    parser.add_argument("--record", action="store_true",
                        help="Save output as GIF/frames")
    parser.add_argument("--no-psnr", action="store_true",
                        help="Skip real-game PSNR comparison (faster)")
    parser.add_argument("--steps", type=int, default=config.DDIM_STEPS,
                        help=f"DDIM steps (default: {config.DDIM_STEPS}; paper: 4)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("\nLoading model...")
    model, num_actions = load_model(device=device)

    # Override DDIM steps if specified
    config.DDIM_STEPS = args.steps

    frames, psnrs = run_autoregressive_game(
        model=model,
        num_actions=num_actions,
        mode=args.mode,
        n_frames=args.frames,
        record=args.record,
        show_psnr=not args.no_psnr,
    )

    print(f"\n✅ Done! Neural game engine ran for {len(frames)} frames.")
    print(f"   Run 'python visualize.py' to see training curves and comparisons.")


if __name__ == "__main__":
    main()
