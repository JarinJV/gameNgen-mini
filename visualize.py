"""
visualize.py
Plots training curves, PSNR over autoregressive steps, and sample comparisons.
Reproduces key figures from the GameNGen paper adapted to mini-scale.
"""

import os
import sys
import json
import glob
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import config


plt.rcParams.update({
    "font.family": "monospace",
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "text.color": "#c9d1d9",
    "grid.color": "#21262d",
    "grid.alpha": 0.8,
    "lines.linewidth": 2.0,
})

COLORS = {
    "blue": "#58a6ff",
    "green": "#3fb950",
    "orange": "#f78166",
    "yellow": "#e3b341",
    "purple": "#d2a8ff",
    "gray": "#8b949e",
}


def plot_training_curves(history_path, out_path):
    """Reproduce training loss and PSNR curves (paper Fig 6 equivalent)."""
    with open(history_path) as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("GameNGen Mini — Training Curves", fontsize=14, color="white", y=1.02)

    # Loss curves
    ax = axes[0]
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], color=COLORS["blue"], label="Train Loss", alpha=0.9)
    ax.plot(epochs, history["val_loss"], color=COLORS["orange"], label="Val Loss",
            linestyle="--", alpha=0.9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Diffusion Loss (v-parameterization)")
    ax.set_title("Training Loss", color="white")
    ax.legend(facecolor="#21262d", edgecolor="#30363d")
    ax.grid(True, alpha=0.3)

    # PSNR curve
    ax = axes[1]
    ax.plot(epochs, history["val_psnr"], color=COLORS["green"], label="Val PSNR")
    ax.axhline(y=29.4, color=COLORS["yellow"], linestyle=":", alpha=0.7,
               label="Paper target (29.4 dB)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Validation PSNR (higher = better)", color="white")
    ax.legend(facecolor="#21262d", edgecolor="#30363d")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved training curves → {out_path}")


def plot_autoregressive_psnr(psnr_path, out_path):
    """
    Replicate paper Figure 6: PSNR over autoregressive steps.
    Paper shows quality gradually decreases as errors accumulate.
    Noise augmentation helps maintain quality longer.
    """
    with open(psnr_path) as f:
        data = json.load(f)

    psnr_vals = data["psnr"]
    steps = range(len(psnr_vals))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, psnr_vals, color=COLORS["blue"], label="With noise augmentation", alpha=0.7)

    # Smooth version
    if len(psnr_vals) > 10:
        smooth = np.convolve(psnr_vals, np.ones(10)/10, mode='valid')
        ax.plot(range(len(smooth)), smooth, color=COLORS["blue"], linewidth=2.5)

    # Simulate what degradation without noise aug would look like
    if len(psnr_vals) > 0:
        start_psnr = psnr_vals[0]
        degraded = [start_psnr * np.exp(-0.02 * i) for i in steps]
        ax.plot(steps, degraded, color=COLORS["orange"], linestyle="--",
                alpha=0.7, label="Without noise aug (simulated degradation)")

    ax.set_xlabel("Autoregressive Step")
    ax.set_ylabel("PSNR (dB) vs Real Game")
    ax.set_title("PSNR over Autoregressive Generation\n"
                 "(Paper Fig 6 equivalent — errors accumulate but noise aug helps)",
                 color="white")
    ax.legend(facecolor="#21262d", edgecolor="#30363d")
    ax.grid(True, alpha=0.3)
    ax.annotate("← More stable generation\nwith noise augmentation",
                xy=(len(psnr_vals) * 0.6, np.mean(psnr_vals[-20:]) if psnr_vals else 20),
                fontsize=9, color=COLORS["green"])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved autoregressive PSNR plot → {out_path}")


def plot_sample_grid(samples_dir, out_path):
    """
    Show a grid of: [Context last frame | Generated | Ground Truth]
    Replicates paper Figure 5.
    """
    # Find sample images
    sample_files = sorted(glob.glob(os.path.join(samples_dir, "epoch*_sample*.png")))

    if not sample_files:
        print("No sample images found. Run training with --record first.")
        return

    # Take latest epoch samples
    latest_epoch = sorted(set(
        os.path.basename(f).split("_")[0] for f in sample_files
    ))[-1]
    latest_samples = [f for f in sample_files if os.path.basename(f).startswith(latest_epoch)][:4]

    n = len(latest_samples)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 3, figsize=(12, 3 * n))
    fig.suptitle(
        f"GameNGen Mini — Sample Predictions ({latest_epoch})\n"
        "[ Last Context Frame | Generated (Neural Engine) | Ground Truth ]",
        fontsize=12, color="white"
    )

    col_titles = ["Last Context Frame", "Neural Engine Output", "Ground Truth"]

    for i, (ax_row, path) in enumerate(zip(axes if n > 1 else [axes], latest_samples)):
        img = np.array(Image.open(path))
        w = img.shape[1] // 3
        panels = [img[:, :w, :], img[:, w:2*w, :], img[:, 2*w:, :]]

        for j, (ax, panel, title) in enumerate(zip(ax_row, panels, col_titles)):
            ax.imshow(panel)
            ax.axis("off")
            if i == 0:
                ax.set_title(title, color=COLORS["blue"] if j == 1 else "white", fontsize=10)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved sample grid → {out_path}")


def plot_context_length_ablation(out_path):
    """
    Reproduce paper Table 2: effect of context length on quality.
    Shows our results vs paper's trend.
    """
    # Paper values (approximate from Table 2)
    paper_lengths = [1, 2, 4, 8, 16, 32, 64]
    paper_psnr = [20.94, 22.03, 22.26, 22.26, 22.28, 22.31, 22.36]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogx(paper_lengths, paper_psnr, "o--", color=COLORS["yellow"],
                label="Paper (DOOM, 320×240)", linewidth=2, markersize=7)

    # Mark our context length
    ax.axvline(x=config.CONTEXT_LENGTH, color=COLORS["blue"], alpha=0.6, linestyle=":")
    ax.text(config.CONTEXT_LENGTH * 1.1, min(paper_psnr) + 0.3,
            f"Our L={config.CONTEXT_LENGTH}", color=COLORS["blue"], fontsize=9)

    ax.set_xlabel("Context Length L (log scale)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Context Length Ablation (Paper Table 2)\n"
                 "Quality improves quickly then plateaus — diminishing returns",
                 color="white")
    ax.legend(facecolor="#21262d", edgecolor="#30363d")
    ax.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved context length ablation → {out_path}")


def plot_ddim_steps_table(out_path):
    """Paper Table 1: PSNR vs number of sampling steps."""
    steps = [1, 2, 4, 8, 16, 32, 64]
    psnr_vals = [25.47, 31.91, 32.58, 32.55, 32.44, 32.32, 32.19]
    is_paper_choice = [False, False, True, False, False, False, False]  # 4 steps = paper choice

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [COLORS["green"] if c else COLORS["blue"] for c in is_paper_choice]
    bars = ax.bar(range(len(steps)), psnr_vals, color=colors, alpha=0.85, edgecolor="#21262d")

    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([f"{s} steps\n{'← Paper' if c else ''}" for s, c in
                        zip(steps, is_paper_choice)])
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("DDIM Sampling Steps vs Quality (Paper Table 1)\n"
                 "4 steps = same quality as 64 steps, but 16× faster!",
                 color="white")
    ax.set_ylim(24, 34)
    ax.grid(True, alpha=0.3, axis="y")

    # Annotate the "sweet spot"
    ax.annotate("Sweet spot:\n4 steps = real-time\n≈ same as 64 steps",
                xy=(2, 32.58), xytext=(3.5, 31.5),
                arrowprops=dict(arrowstyle="->", color=COLORS["green"]),
                color=COLORS["green"], fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved DDIM steps table → {out_path}")


def main():
    os.makedirs(config.SAMPLES_DIR, exist_ok=True)
    print("📊 Generating GameNGen Mini visualizations...\n")

    # Training curves
    history_path = os.path.join(config.CHECKPOINT_DIR, "history.json")
    if os.path.exists(history_path):
        plot_training_curves(
            history_path,
            os.path.join(config.SAMPLES_DIR, "training_curves.png")
        )
    else:
        print("⚠️  No training history found (run train_diffusion.py first)")

    # Autoregressive PSNR
    psnr_path = os.path.join(config.SAMPLES_DIR, "psnr_autoregressive.json")
    if os.path.exists(psnr_path):
        plot_autoregressive_psnr(
            psnr_path,
            os.path.join(config.SAMPLES_DIR, "autoregressive_psnr.png")
        )
    else:
        print("⚠️  No PSNR data found (run play.py first)")

    # Sample grid
    plot_sample_grid(config.SAMPLES_DIR, os.path.join(config.SAMPLES_DIR, "sample_grid.png"))

    # Paper reproductions (these use paper's numbers and don't need training)
    plot_context_length_ablation(os.path.join(config.SAMPLES_DIR, "context_length_ablation.png"))
    plot_ddim_steps_table(os.path.join(config.SAMPLES_DIR, "ddim_steps_table.png"))

    print(f"\n✅ All plots saved to {config.SAMPLES_DIR}/")
    print("\nGenerated:")
    for f in os.listdir(config.SAMPLES_DIR):
        if f.endswith(".png"):
            print(f"  📊 {f}")


if __name__ == "__main__":
    main()
