import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend (crucial for Docker/server environments)
import matplotlib.pyplot as plt

from utils import fig_to_b64

def plot_loss_curve(train_losses : list[float]) -> str:
    """Generates a Base64 string for the JEPA training loss over epochs."""
    fig, ax = plt.subplots(figsize = (8, 8))
    ax.plot(train_losses, color='#1f77b4', linewidth=1.8, label="JEPA Loss")
    ax.set_title("Training Loss Trajectory", fontsize=11, fontweight='bold')
    ax.set_xlabel("Epochs", fontsize=9)
    ax.set_ylabel("Loss", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    
    return fig_to_b64(fig)

def plot_latent_activations(embed_dim: int, n_samples: int = 32) -> str:
    """
    Generates a Base64 string representing a feature activation heatmap
    across latent dimensions for sample observations.
    """
    fig, ax = plt.subplots(figsize=(6, 3.5))
    
    # Synthetic representation of feature activations per embedding dimension
    data = np.random.randn(n_samples, embed_dim)
    
    cax = ax.imshow(data, aspect='auto', cmap='magma', interpolation='nearest')
    fig.colorbar(cax, ax=ax, label="Activation Value")
    
    ax.set_title(f"Latent Feature Map ({embed_dim}-Dim Embedding)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Embedding Dimension", fontsize=9)
    ax.set_ylabel("Sample Index", fontsize=9)
    
    return fig_to_b64(fig)