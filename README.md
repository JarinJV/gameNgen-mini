# 🎮 GameNGen Mini — Neural Game Engine (CPU-Friendly)

> A mini-implementation of the [GameNGen paper](https://arxiv.org/abs/2408.14837) (ICLR 2025)  
> Runs on **any laptop** — no GPU required, trains in minutes.

---

## 📖 What Is This?

GameNGen showed that a **diffusion model** can simulate an entire video game in real-time — no game engine code, just neural network weights. This repo implements the same two-phase pipeline on a simple environment:

```
Phase 1: RL Agent plays the game → records trajectories
Phase 2: Diffusion model learns to predict the next frame
         given past frames + actions
```

At inference time, the model IS the game engine.

---

## 🏗️ Architecture

```
gamengen-mini/
├── agent/
│   ├── ppo_agent.py        # PPO RL agent (Phase 1)
│   └── env_wrapper.py      # Environment wrapper
├── diffusion/
│   ├── unet.py             # Lightweight U-Net denoiser
│   ├── ddim.py             # DDIM sampler (4-step inference)
│   ├── noise_aug.py        # Noise augmentation (anti-drift)
│   └── model.py            # Full GameNGen diffusion model
├── data/
│   └── trajectory_dataset.py  # Dataset from recorded trajectories
├── train_agent.py          # Phase 1: Train RL agent & collect data
├── train_diffusion.py      # Phase 2: Train diffusion model
├── play.py                 # Interactive inference (play the neural game!)
├── visualize.py            # Plot training curves & samples
├── config.py               # All hyperparameters
└── requirements.txt
```

---

## ⚡ Quickstart

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Phase 1 — Train RL Agent & Collect Trajectories
```bash
python train_agent.py
```
This trains a PPO agent on CartPole-v1 for ~5 minutes and saves trajectories to `data/trajectories.pkl`.

### 3. Phase 2 — Train Diffusion Model
```bash
python train_diffusion.py
```
Trains the U-Net diffusion model on the recorded trajectories (~10 min on CPU).

### 4. Play the Neural Game!
```bash
python play.py
```
The neural network now simulates the game. Watch it generate frames autoregressively!

### 5. Visualize Results
```bash
python visualize.py
```

---

## 🔬 Key Concepts Implemented

| Paper Concept 		| Implementation 						|
|---				|---								|
| RL agent data collection 	| PPO agent on CartPole/custom env 				|
| Action conditioning 		| Action embedding → cross-attention 				|
| Frame conditioning 		| Encoded frames concatenated to noisy latents 		|
| Noise augmentation 		| Gaussian noise added to context frames during training 	|
| DDIM 4-step sampling 	| Fast inference matching paper's approach 			|
| Autoregressive generation 	| Model feeds its own outputs back as context 		|
| Teacher forcing training 	| Train on ground-truth frames, infer autoregressively 	|

---

## 🎛️ Configuration (`config.py`)

```python
CONTEXT_LENGTH = 8        # Past frames to condition on (paper uses 64)
IMAGE_SIZE = 64           # Frame resolution (paper uses 320x240)
LATENT_DIM = 32           # Latent space size
DIFFUSION_STEPS = 1000    # Training noise steps
DDIM_STEPS = 4            # Inference steps (matches paper!)
NOISE_AUG_MAX = 0.7       # Max noise augmentation level (matches paper!)
AGENT_TIMESTEPS = 50_000  # RL training steps
BATCH_SIZE = 32           # Training batch size
```

---

## 📊 Expected Results (CPU, ~15 min total)

- Agent reaches ~200 reward on CartPole in ~2 min
- Diffusion model PSNR improves from ~15 → ~25 dB over training
- Generated frames visually match game frames with ~85% accuracy
- Autoregressive generation stays stable for 30+ frames

---

## 🔧 Swap In Your Own Game

1. Replace `env_wrapper.py` with any Gymnasium environment
2. Adjust `IMAGE_SIZE` in `config.py`  
3. Re-run Phase 1 and Phase 2

Works with: CartPole, LunarLander, Atari (with `ale-py`), custom envs.

---

## 📚 Reference

```bibtex
@inproceedings{valevski2025gamengen,
  title={Diffusion Models Are Real-Time Game Engines},
  author={Valevski, Dani and Leviathan, Yaniv and Arar, Moab and Fruchter, Shlomi},
  booktitle={ICLR},
  year={2025}
}
```

---

## 🧠 How It Differs From The Paper

| 			| Paper 			| This Repo 				|
|---			|---				|---					|
| Game 		| DOOM 			| CartPole / simple envs 		|
| Resolution 		| 320×240 			| 64×64 				|
| Context length 	| 64 frames 			| 8 frames 				|
| Base model 		| Stable Diffusion v1.4 	| Lightweight U-Net from scratch 	|
| Hardware 		| 128 TPU-v5 			| Any CPU/laptop 			|
| Training time 	| Days 			| ~15 minutes 				|
| FPS 			| 20 				| ~5–10 				|
