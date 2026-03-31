"""
data/trajectory_dataset.py
Dataset that loads recorded agent trajectories and samples
(context_frames, context_actions, target_frame) windows.

Paper: "The entirety of the agent's actions and observations corpus T_agent
during training is maintained and becomes the training dataset for the
generative model in a second stage."
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class TrajectoryDataset(Dataset):
    """
    Loads all recorded trajectories and serves windowed samples.

    Each sample:
        context_frames:  (L, H, W, C) float32 in [0, 1]
        context_actions: (L,) int
        target_frame:    (H, W, C) float32 in [0, 1]
        target_action:   int (action taken to reach target)

    Sampling: slide a window of size (L+1) over each trajectory.
    With large enough L, the model sees enough history.
    """

    def __init__(
        self,
        trajectories_path=config.TRAJECTORIES_PATH,
        context_length=config.CONTEXT_LENGTH,
        image_size=config.IMAGE_SIZE,
    ):
        self.context_length = context_length
        self.image_size = image_size

        print(f"Loading trajectories from {trajectories_path}...")
        with open(trajectories_path, "rb") as f:
            self.trajectories = pickle.load(f)

        # Build flat index: list of (traj_idx, start_idx)
        self.index = []
        for i, traj in enumerate(self.trajectories):
            frames = traj["frames"]
            # Need at least L+1 frames for one context window
            for start in range(len(frames) - context_length):
                self.index.append((i, start))

        print(f"Loaded {len(self.trajectories)} trajectories → "
              f"{len(self.index)} training windows")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        traj_idx, start = self.index[idx]
        traj = self.trajectories[traj_idx]

        frames = traj["frames"]    # List of (H, W, C) uint8 arrays
        actions = traj["actions"]  # List of ints

        # Context window: [start, start+L)
        end = start + self.context_length
        ctx_frames = np.stack(frames[start:end]).astype(np.float32) / 255.0
        ctx_actions = np.array(actions[start:end], dtype=np.int64)

        # Target: next frame after context
        tgt_frame = np.array(frames[end], dtype=np.float32) / 255.0

        return {
            "context_frames": torch.FloatTensor(ctx_frames),    # (L, H, W, 3)
            "context_actions": torch.LongTensor(ctx_actions),   # (L,)
            "target_frame": torch.FloatTensor(tgt_frame),       # (H, W, 3)
        }


def get_dataloader(
    trajectories_path=config.TRAJECTORIES_PATH,
    batch_size=config.DIFFUSION_BATCH_SIZE,
    shuffle=True,
    num_workers=0,
):
    dataset = TrajectoryDataset(trajectories_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


def compute_dataset_stats(trajectories_path=config.TRAJECTORIES_PATH):
    """Print statistics about the recorded dataset."""
    with open(trajectories_path, "rb") as f:
        trajs = pickle.load(f)

    lengths = [len(t["frames"]) for t in trajs]
    total_frames = sum(lengths)
    total_actions = sum(len(t["actions"]) for t in trajs)

    print(f"\n📊 Dataset Statistics:")
    print(f"  Trajectories: {len(trajs)}")
    print(f"  Total frames: {total_frames}")
    print(f"  Total actions: {total_actions}")
    print(f"  Avg episode length: {np.mean(lengths):.1f} ± {np.std(lengths):.1f}")
    print(f"  Min/Max length: {min(lengths)} / {max(lengths)}")

    # Action distribution
    all_actions = []
    for t in trajs:
        all_actions.extend(t["actions"])
    unique, counts = np.unique(all_actions, return_counts=True)
    print(f"  Action distribution:")
    for a, c in zip(unique, counts):
        print(f"    Action {a}: {c} ({100*c/len(all_actions):.1f}%)")

    return {"trajectories": len(trajs), "total_frames": total_frames}


if __name__ == "__main__":
    if os.path.exists(config.TRAJECTORIES_PATH):
        stats = compute_dataset_stats()
        loader = get_dataloader(batch_size=4)
        batch = next(iter(loader))
        print(f"\nSample batch shapes:")
        for k, v in batch.items():
            print(f"  {k}: {v.shape} ({v.dtype})")
    else:
        print(f"No trajectories found at {config.TRAJECTORIES_PATH}")
        print("Run train_agent.py first to collect data.")
