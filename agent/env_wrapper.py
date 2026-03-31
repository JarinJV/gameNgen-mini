"""
agent/env_wrapper.py
Wraps a Gymnasium environment to return rendered RGB frames at a fixed size.
Swap out the env here to use a different game.
"""

import gymnasium as gym
import numpy as np
from PIL import Image
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class FrameRenderWrapper(gym.Wrapper):
    """
    Wraps any Gymnasium env so that observations are rendered RGB frames
    resized to (IMAGE_SIZE, IMAGE_SIZE, 3), normalized to [0, 1].

    This mirrors GameNGen's setup: the model sees pixels, not state vectors.
    """

    def __init__(self, env, image_size=config.IMAGE_SIZE):
        super().__init__(env)
        self.image_size = image_size
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0,
            shape=(image_size, image_size, 3),
            dtype=np.float32
        )

    def _get_frame(self):
        """Render and resize current frame."""
        try:
            frame = self.env.render()
        except Exception:
            frame = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)

        if frame is None:
            frame = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)

        img = Image.fromarray(frame.astype(np.uint8))
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        return np.array(img, dtype=np.float32) / 255.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        frame = self._get_frame()
        return frame, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        frame = self._get_frame()
        return frame, reward, terminated, truncated, info


def make_env(env_name=config.ENV_NAME, image_size=config.IMAGE_SIZE, seed=0):
    """Create a frame-rendering environment."""
    env = gym.make(env_name, render_mode="rgb_array")
    env = FrameRenderWrapper(env, image_size=image_size)
    env.reset(seed=seed)
    return env


if __name__ == "__main__":
    # Quick test
    env = make_env()
    frame, _ = env.reset()
    print(f"Frame shape: {frame.shape}, dtype: {frame.dtype}, range: [{frame.min():.2f}, {frame.max():.2f}]")
    frame, reward, done, trunc, info = env.step(env.action_space.sample())
    print(f"After step — reward: {reward}, done: {done}")
    env.close()
    print("✅ Environment wrapper OK")
