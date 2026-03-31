"""
agent/ppo_agent.py
Lightweight PPO agent for Phase 1 data collection.
Mirrors the paper's approach: train agent, record ALL trajectories
(including early random-ish behavior) as training data for the diffusion model.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class ActorCritic(nn.Module):
    """
    Simple CNN actor-critic for visual observations.
    Paper uses CNN feature extractor + 2-layer MLP heads.
    """

    def __init__(self, num_actions, image_size=config.IMAGE_SIZE):
        super().__init__()
        # CNN backbone (processes frame observations)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),  # 64→32
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 32→16
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),  # 16→16
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),                     # →4×4
            nn.Flatten(),
        )
        cnn_out = 64 * 4 * 4  # 1024

        # Actor head
        self.actor = nn.Sequential(
            nn.Linear(cnn_out, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )

        # Critic head
        self.critic = nn.Sequential(
            nn.Linear(cnn_out, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        """x: (B, H, W, C) float frames → features"""
        # Convert HWC → CHW
        x = x.permute(0, 3, 1, 2)
        features = self.cnn(x)
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return logits, value

    def get_action(self, frame_tensor):
        """Sample action and compute log prob + value."""
        logits, value = self(frame_tensor)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob, value


class RolloutBuffer:
    """Stores one rollout worth of transitions."""

    def __init__(self, n_steps, n_envs=1):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.clear()

    def clear(self):
        self.frames = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def add(self, frame, action, log_prob, reward, value, done):
        self.frames.append(frame)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_returns(self, last_value, gamma=config.AGENT_GAMMA,
                        gae_lambda=config.AGENT_GAE_LAMBDA):
        """Compute GAE advantages and returns."""
        advantages = []
        gae = 0
        values = self.values + [last_value]
        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + gamma * values[t+1] * (1 - self.dones[t]) - values[t]
            gae = delta + gamma * gae_lambda * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, self.values)]
        return advantages, returns


class PPOAgent:
    """
    PPO agent. Trains on frame observations.
    Records all trajectories for diffusion model training (Phase 2).
    """

    def __init__(self, num_actions, lr=config.AGENT_LEARNING_RATE):
        self.model = ActorCritic(num_actions)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.num_actions = num_actions

    def _to_tensor(self, frame):
        if isinstance(frame, np.ndarray):
            return torch.FloatTensor(frame).unsqueeze(0)
        return frame

    def collect_rollout(self, env, n_steps=config.AGENT_N_STEPS):
        """Collect n_steps of experience."""
        buffer = RolloutBuffer(n_steps)
        frame, _ = env.reset()

        episode_reward = 0
        episode_rewards = []

        for _ in range(n_steps):
            frame_t = self._to_tensor(frame)
            with torch.no_grad():
                action, log_prob, value = self.model.get_action(frame_t)

            next_frame, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer.add(
                frame.copy(), action, log_prob.item(),
                reward, value.item(), float(done)
            )

            episode_reward += reward
            frame = next_frame

            if done:
                episode_rewards.append(episode_reward)
                episode_reward = 0
                frame, _ = env.reset()

        # Final value for GAE
        frame_t = self._to_tensor(frame)
        with torch.no_grad():
            _, last_value = self.model(frame_t)

        return buffer, last_value.item(), episode_rewards

    def update(self, buffer, n_epochs=config.AGENT_N_EPOCHS,
               batch_size=config.AGENT_BATCH_SIZE,
               clip_eps=0.2, entropy_coef=config.AGENT_ENTROPY_COEF):
        """PPO update step."""
        advantages, returns = buffer.compute_returns(0.0)

        frames = torch.FloatTensor(np.array(buffer.frames))
        actions = torch.LongTensor(buffer.actions)
        old_log_probs = torch.FloatTensor(buffer.log_probs)
        returns_t = torch.FloatTensor(returns)
        advantages_t = torch.FloatTensor(advantages)
        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        total_loss = 0
        n = len(buffer.frames)

        for _ in range(n_epochs):
            indices = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = indices[start:start + batch_size]
                batch_frames = frames[idx]
                batch_actions = actions[idx]
                batch_old_lp = old_log_probs[idx]
                batch_returns = returns_t[idx]
                batch_adv = advantages_t[idx]

                logits, values = self.model(batch_frames)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                ratio = (new_log_probs - batch_old_lp).exp()
                pg_loss1 = -batch_adv * ratio
                pg_loss2 = -batch_adv * ratio.clamp(1 - clip_eps, 1 + clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                value_loss = 0.5 * (values - batch_returns).pow(2).mean()

                loss = pg_loss + 0.5 * value_loss - entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), config.GRAD_CLIP)
                self.optimizer.step()

                total_loss += loss.item()

        return total_loss

    def save(self, path):
        torch.save(self.model.state_dict(), path)
        print(f"Agent saved → {path}")

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"Agent loaded ← {path}")
