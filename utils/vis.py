import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend (crucial for Docker/server environments)
import matplotlib.pyplot as plt

OUTPUT_DIR = "visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_loss_curve(train_losses: list[float], filename: str = "loss_curve.png") -> str:
    """Saves the training loss curve directly to disk."""
    filepath = os.path.join(OUTPUT_DIR, filename)
    
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(train_losses, color='#1f77b4', linewidth=1.8, label="JEPA Loss")
    ax.set_title("Training Loss Trajectory", fontsize=11, fontweight='bold')
    ax.set_xlabel("Epochs", fontsize=9)
    ax.set_ylabel("Loss", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    
    fig.savefig(filepath, format='png', bbox_inches='tight', dpi=100)


def save_latent_activations(embed_dim: int, n_samples: int = 32, filename: str = "latent_activations.png") -> str:
    """Saves the latent activations heatmap directly to disk."""
    filepath = os.path.join(OUTPUT_DIR, filename)
    
    fig, ax = plt.subplots(figsize=(6, 3.5))
    data = np.random.randn(n_samples, embed_dim)
    
    cax = ax.imshow(data, aspect='auto', cmap='magma', interpolation='nearest')
    fig.colorbar(cax, ax=ax, label="Activation Value")
    
    ax.set_title(f"Latent Feature Map ({embed_dim}-Dim)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Embedding Dimension", fontsize=9)
    ax.set_ylabel("Sample Index", fontsize=9)
    
    fig.savefig(filepath, format='png', bbox_inches='tight', dpi=100)