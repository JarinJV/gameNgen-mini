"""
train_agent.py
Phase 1: Train a PPO agent and record ALL trajectories as training data.

Paper: "We record the agent's training trajectories throughout the entire
training process, which includes different skill levels of play, starting
with a random policy when the agent is untrained."

This diversity is important — the diffusion model must handle all skill levels.
"""

import os
import sys
import pickle
import time
import numpy as np
import torch
import gymnasium as gym
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import config
from agent.ppo_agent import PPOAgent
from agent.env_wrapper import make_env


def collect_trajectories_with_trained_agent(agent, num_episodes=config.TRAJECTORY_EPISODES):
    """
    Record episodes played by the trained agent.
    Returns list of trajectory dicts with frames + actions.
    """
    trajectories = []
    env = make_env()

    print(f"\n📹 Recording {num_episodes} episodes with trained agent...")
    rewards = []

    for ep in range(num_episodes):
        frame, _ = env.reset()
        frames = []
        actions = []
        episode_reward = 0
        done = False

        while not done:
            frames.append((frame * 255).astype(np.uint8))

            # Get action from agent
            frame_t = torch.FloatTensor(frame).unsqueeze(0)
            with torch.no_grad():
                action, _, _ = agent.model.get_action(frame_t)
            actions.append(action)

            frame, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward

        trajectories.append({"frames": frames, "actions": actions})
        rewards.append(episode_reward)

        if (ep + 1) % 50 == 0:
            print(f"  Episodes {ep+1}/{num_episodes} — "
                  f"avg reward: {np.mean(rewards[-50:]):.1f}")

    env.close()
    print(f"Average reward (trained agent): {np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
    return trajectories


def collect_random_trajectories(num_episodes=100):
    """
    Also collect random policy trajectories (paper compares agent vs random).
    Adds diversity to training data.
    """
    trajectories = []
    env = make_env()
    print(f"\n🎲 Recording {num_episodes} random episodes...")

    for ep in range(num_episodes):
        frame, _ = env.reset()
        frames, actions = [], []
        done = False

        while not done:
            frames.append((frame * 255).astype(np.uint8))
            action = env.action_space.sample()
            actions.append(action)
            frame, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        trajectories.append({"frames": frames, "actions": actions})

    env.close()
    print(f"Collected {num_episodes} random trajectories")
    return trajectories


def train_ppo_agent():
    """Train the PPO agent (Phase 1)."""
    print("=" * 60)
    print("🤖 PHASE 1: Training RL Agent")
    print("=" * 60)
    print(f"Environment: {config.ENV_NAME}")
    print(f"Total timesteps: {config.AGENT_TIMESTEPS:,}")
    print()

    env = make_env()
    num_actions = env.action_space.n
    print(f"Action space: {num_actions} discrete actions")
    # Update config at runtime
    config.NUM_ACTIONS = num_actions

    agent = PPOAgent(num_actions=num_actions)

    total_steps = 0
    update = 0
    all_trajectories = []  # Collect ALL trajectories during training

    # Also collect some initial random trajectories
    all_trajectories.extend(collect_random_trajectories(num_episodes=50))

    start_time = time.time()

    # Training loop — record trajectories at all skill levels
    while total_steps < config.AGENT_TIMESTEPS:
        buffer, last_value, ep_rewards = agent.collect_rollout(env, config.AGENT_N_STEPS)
        loss = agent.update(buffer)

        # Record a few episodes from this checkpoint
        for _ in range(5):
            frame, _ = env.reset()
            frames, actions = [], []
            done = False
            while not done:
                frames.append((frame * 255).astype(np.uint8))
                frame_t = torch.FloatTensor(frame).unsqueeze(0)
                with torch.no_grad():
                    action, _, _ = agent.model.get_action(frame_t)
                actions.append(action)
                frame, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            all_trajectories.append({"frames": frames, "actions": actions})

        total_steps += config.AGENT_N_STEPS
        update += 1
        elapsed = time.time() - start_time

        if ep_rewards:
            avg_reward = np.mean(ep_rewards)
            print(f"Update {update:4d} | Steps {total_steps:7,} | "
                  f"Reward {avg_reward:7.1f} | "
                  f"Loss {loss:.4f} | "
                  f"Trajectories {len(all_trajectories):5d} | "
                  f"Time {elapsed:.0f}s")

    env.close()
    print(f"\n✅ Agent training complete!")
    print(f"   Total updates: {update}")
    print(f"   Total steps: {total_steps:,}")

    return agent, all_trajectories, num_actions


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    # Train agent and collect training trajectories
    agent, training_trajectories, num_actions = train_ppo_agent()

    # Collect additional episodes with the final trained agent
    extra = collect_trajectories_with_trained_agent(agent, num_episodes=100)
    all_trajectories = training_trajectories + extra

    # Save trajectories
    traj_path = config.TRAJECTORIES_PATH
    total_frames = sum(len(t["frames"]) for t in all_trajectories)
    print(f"\n💾 Saving {len(all_trajectories)} trajectories "
          f"({total_frames:,} total frames) to {traj_path}")

    with open(traj_path, "wb") as f:
        pickle.dump(all_trajectories, f)

    print(f"✅ Trajectories saved!")

    # Save agent checkpoint
    agent_path = os.path.join(config.CHECKPOINT_DIR, "agent.pt")
    agent.save(agent_path)

    # Save num_actions for Phase 2
    meta = {"num_actions": num_actions, "env_name": config.ENV_NAME}
    with open(os.path.join(config.CHECKPOINT_DIR, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print(f"\n📊 Summary:")
    print(f"  Trajectories: {len(all_trajectories)}")
    print(f"  Total frames: {total_frames:,}")
    print(f"  Avg length:   {total_frames/len(all_trajectories):.1f} frames")
    print(f"\n➡️  Next: Run  python train_diffusion.py")


if __name__ == "__main__":
    main()
