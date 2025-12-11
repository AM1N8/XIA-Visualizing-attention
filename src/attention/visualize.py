"""
Visualization utilities for attention weights and rollout.
"""
from typing import List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure

from ..config import FIGSIZE, CMAP, DPI


def plot_attention_matrix(
    tokens: List[str],
    attention_matrix: np.ndarray,
    layer: Optional[int] = None,
    head: Optional[int] = None,
    figsize: Tuple[int, int] = FIGSIZE,
    cmap: str = CMAP,
    title: Optional[str] = None,
    save_path: Optional[str] = None
) -> Figure:
    """
    Plot a single attention matrix as a heatmap.
    
    Args:
        tokens: List of token strings
        attention_matrix: 2D attention matrix (seq_len, seq_len)
        layer: Layer index (for title)
        head: Head index (for title)
        figsize: Figure size tuple
        cmap: Colormap name
        title: Custom title (overrides layer/head title)
        save_path: Path to save figure
        
    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    
    # Create heatmap
    sns.heatmap(
        attention_matrix,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap=cmap,
        cbar=True,
        square=True,
        ax=ax,
        vmin=0,
        vmax=attention_matrix.max()
    )
    
    # Set title
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    elif layer is not None and head is not None:
        ax.set_title(f"Attention: Layer {layer}, Head {head}", fontsize=14, fontweight='bold')
    else:
        ax.set_title("Attention Matrix", fontsize=14, fontweight='bold')
    
    ax.set_xlabel("Key (Attending To)", fontsize=12)
    ax.set_ylabel("Query (Attending From)", fontsize=12)
    
    # Rotate x-axis labels
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=DPI)
    
    return fig


def plot_multihead_attention(
    tokens: List[str],
    attention_layer: np.ndarray,
    layer_idx: int,
    max_heads: int = 12,
    figsize: Tuple[int, int] = (16, 12),
    cmap: str = CMAP,
    save_path: Optional[str] = None
) -> Figure:
    """
    Plot all attention heads for a single layer in a grid.
    
    Args:
        tokens: List of token strings
        attention_layer: Attention for one layer (num_heads, seq_len, seq_len)
        layer_idx: Layer index for title
        max_heads: Maximum number of heads to display
        figsize: Figure size tuple
        cmap: Colormap name
        save_path: Path to save figure
        
    Returns:
        Matplotlib Figure object
    """
    num_heads = min(attention_layer.shape[0], max_heads)
    
    # Calculate grid dimensions
    ncols = 4
    nrows = (num_heads + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=DPI)
    axes = axes.flatten() if num_heads > 1 else [axes]
    
    for head_idx in range(num_heads):
        ax = axes[head_idx]
        attention_matrix = attention_layer[head_idx]
        
        sns.heatmap(
            attention_matrix,
            xticklabels=tokens if len(tokens) <= 20 else False,
            yticklabels=tokens if len(tokens) <= 20 else False,
            cmap=cmap,
            cbar=True,
            square=True,
            ax=ax,
            vmin=0,
            vmax=attention_matrix.max()
        )
        
        ax.set_title(f"Head {head_idx}", fontsize=10, fontweight='bold')
        
        if len(tokens) <= 20:
            ax.tick_params(axis='x', rotation=45, labelsize=7)
            ax.tick_params(axis='y', rotation=0, labelsize=7)
    
    # Hide empty subplots
    for idx in range(num_heads, len(axes)):
        axes[idx].axis('off')
    
    fig.suptitle(f"Multi-Head Attention: Layer {layer_idx}", fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=DPI)
    
    return fig


def plot_rollout(
    tokens: List[str],
    rollout_matrix: np.ndarray,
    figsize: Tuple[int, int] = FIGSIZE,
    cmap: str = "Blues",
    title: str = "Attention Rollout",
    save_path: Optional[str] = None
) -> Figure:
    """
    Plot attention rollout matrix.
    
    Args:
        tokens: List of token strings
        rollout_matrix: Rollout attention matrix (seq_len, seq_len)
        figsize: Figure size tuple
        cmap: Colormap name
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    
    sns.heatmap(
        rollout_matrix,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap=cmap,
        cbar=True,
        square=True,
        ax=ax,
        vmin=0,
        vmax=rollout_matrix.max()
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Key (Attending To)", fontsize=12)
    ax.set_ylabel("Query (Attending From)", fontsize=12)
    
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=DPI)
    
    return fig


def plot_token_importance(
    tokens: List[str],
    importance_scores: np.ndarray,
    figsize: Tuple[int, int] = (12, 6),
    title: str = "Token Importance (from [CLS])",
    save_path: Optional[str] = None
) -> Figure:
    """
    Plot token importance scores as a bar chart.
    
    Args:
        tokens: List of token strings
        importance_scores: Importance score for each token
        figsize: Figure size tuple
        title: Plot title
        save_path: Path to save figure
        
    Returns:
        Matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    
    # Create bar plot
    colors = plt.cm.Blues(importance_scores / importance_scores.max())
    bars = ax.bar(range(len(tokens)), importance_scores, color=colors)
    
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha='right')
    ax.set_ylabel("Attention Score", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=DPI)
    
    return fig


def compare_raw_vs_rollout(
    tokens: List[str],
    raw_attention: np.ndarray,
    rollout_attention: np.ndarray,
    layer_idx: int,
    head_idx: int,
    figsize: Tuple[int, int] = (16, 6),
    save_path: Optional[str] = None
) -> Figure:
    """
    Compare raw attention vs rollout side by side.
    
    Args:
        tokens: List of token strings
        raw_attention: Raw attention matrix for specific layer/head
        rollout_attention: Rollout attention matrix
        layer_idx: Layer index for title
        head_idx: Head index for title
        figsize: Figure size tuple
        save_path: Path to save figure
        
    Returns:
        Matplotlib Figure object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=DPI)
    
    # Plot raw attention
    sns.heatmap(
        raw_attention,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="viridis",
        cbar=True,
        square=True,
        ax=ax1,
        vmin=0,
        vmax=raw_attention.max()
    )
    ax1.set_title(f"Raw Attention\nLayer {layer_idx}, Head {head_idx}", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Key")
    ax1.set_ylabel("Query")
    
    # Plot rollout
    sns.heatmap(
        rollout_attention,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="Blues",
        cbar=True,
        square=True,
        ax=ax2,
        vmin=0,
        vmax=rollout_attention.max()
    )
    ax2.set_title("Attention Rollout\n(All Layers)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Key")
    ax2.set_ylabel("Query")
    
    # Rotate labels
    for ax in [ax1, ax2]:
        ax.tick_params(axis='x', rotation=45, labelsize=8)
        ax.tick_params(axis='y', rotation=0, labelsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=DPI)
    
    return fig