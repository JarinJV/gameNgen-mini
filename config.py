"""
config.py — All hyperparameters for GameNGen Mini.
Tune these to balance speed vs quality.
"""

# ─── Environment ────────────────────────────────────────────────────────────
ENV_NAME = "CartPole-v1"   # Change to any Gymnasium env
IMAGE_SIZE = 64            # Frame resolution (H=W). Paper uses 320×240.
NUM_CHANNELS = 3           # RGB frames

# ─── RL Agent (Phase 1) ──────────────────────────────────────────────────────
AGENT_TIMESTEPS = 50_000   # Total env steps for PPO training
AGENT_N_ENVS = 4           # Parallel environments
AGENT_LEARNING_RATE = 3e-4
AGENT_N_STEPS = 512        # Steps per PPO update
AGENT_BATCH_SIZE = 64
AGENT_N_EPOCHS = 10
AGENT_GAMMA = 0.99
AGENT_GAE_LAMBDA = 0.95
AGENT_ENTROPY_COEF = 0.1   # Paper uses 0.1

# ─── Trajectory Collection ───────────────────────────────────────────────────
TRAJECTORY_EPISODES = 500      # Episodes to record after agent training
MAX_EPISODE_STEPS = 200        # Max steps per episode
TRAJECTORIES_PATH = "data/trajectories.pkl"

# ─── Diffusion Model (Phase 2) ───────────────────────────────────────────────
CONTEXT_LENGTH = 8         # Past frames to condition on. Paper uses 64.
LATENT_CHANNELS = 4        # Latent space channels
LATENT_SIZE = IMAGE_SIZE // 4  # Spatial latent size after 4x downsampling

# U-Net architecture
UNET_BASE_CHANNELS = 64   # Base channel count (paper uses much larger)
UNET_CHANNEL_MULTS = (1, 2, 4)  # Channel multipliers per resolution

# Diffusion schedule
DIFFUSION_TIMESTEPS = 1000  # Training noise levels
BETA_START = 1e-4
BETA_END = 0.02

# Inference
DDIM_STEPS = 4             # Inference steps — matches paper! (4 steps = real-time)
CFG_SCALE = 1.5            # Classifier-free guidance scale. Paper uses 1.5.
CONTEXT_DROPOUT_PROB = 0.1 # Drop context for CFG training. Paper uses 0.1.

# Noise augmentation — critical for autoregressive stability
NOISE_AUG_MAX = 0.7        # Max noise added to context frames. Paper uses 0.7.
NOISE_AUG_BUCKETS = 10     # Embedding buckets for noise level. Paper uses 10.

# Training
DIFFUSION_EPOCHS = 30
DIFFUSION_BATCH_SIZE = 32
DIFFUSION_LR = 2e-4        # Paper uses 2e-5 (we use higher LR for smaller model)
GRAD_CLIP = 1.0            # Gradient clipping. Paper uses 1.0.
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_EVERY = 5       # Save every N epochs

# Action embedding
NUM_ACTIONS = 2            # CartPole: left/right. Override per env.
ACTION_EMBED_DIM = 32      # Action token embedding dimension

# ─── Visualization ───────────────────────────────────────────────────────────
SAMPLES_DIR = "samples"
NUM_SAMPLE_TRAJECTORIES = 4
