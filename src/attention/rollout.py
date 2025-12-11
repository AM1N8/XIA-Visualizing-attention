"""
Attention rollout algorithm implementation.

Based on "Quantifying Attention Flow in Transformers" (Abnar & Zuidema, 2020).
"""
from typing import Optional
import numpy as np


def compute_rollout(
    attention: np.ndarray,
    head_aggregation: str = "mean",
    discard_ratio: float = 0.0
) -> np.ndarray:
    """
    Compute attention rollout across all layers.
    
    Attention rollout recursively combines attention weights across layers
    to show cumulative attention from input to output. The algorithm:
    1. Adds residual connections (identity matrix) to attention
    2. Normalizes each row to sum to 1
    3. Multiplies attention matrices across layers
    
    Args:
        attention: Attention tensor of shape (num_layers, num_heads, seq_len, seq_len)
        head_aggregation: How to aggregate heads ('mean', 'max', 'min')
        discard_ratio: Ratio of lowest attention weights to discard (0-1)
        
    Returns:
        Rollout attention matrix of shape (seq_len, seq_len)
        
    Example:
        >>> attention.shape  # (6, 12, 50, 50)
        >>> rollout = compute_rollout(attention)
        >>> rollout.shape  # (50, 50)
    """
    num_layers, num_heads, seq_len, _ = attention.shape
    
    # Step 1: Aggregate attention heads
    if head_aggregation == "mean":
        attention_aggregated = attention.mean(axis=1)  # (num_layers, seq_len, seq_len)
    elif head_aggregation == "max":
        attention_aggregated = attention.max(axis=1)
    elif head_aggregation == "min":
        attention_aggregated = attention.min(axis=1)
    else:
        raise ValueError(f"Unknown head_aggregation: {head_aggregation}")
    
    # Step 2: Apply discard ratio if specified
    if discard_ratio > 0:
        flat = attention_aggregated.reshape(num_layers, -1)
        threshold = np.percentile(flat, discard_ratio * 100, axis=1, keepdims=True)
        threshold = threshold.reshape(num_layers, 1, 1)
        attention_aggregated = np.where(
            attention_aggregated < threshold,
            0,
            attention_aggregated
        )
    
    # Step 3: Add residual connections (identity matrix)
    identity = np.eye(seq_len)
    attention_with_residual = attention_aggregated + identity
    
    # Step 4: Normalize rows to sum to 1
    row_sums = attention_with_residual.sum(axis=-1, keepdims=True)
    attention_normalized = attention_with_residual / row_sums
    
    # Step 5: Recursively multiply attention matrices
    rollout = attention_normalized[0]
    for layer_idx in range(1, num_layers):
        rollout = np.matmul(attention_normalized[layer_idx], rollout)
    
    return rollout


def compute_layer_rollout(
    attention: np.ndarray,
    layer_idx: int,
    head_aggregation: str = "mean"
) -> np.ndarray:
    """
    Compute attention rollout up to a specific layer.
    
    Args:
        attention: Attention tensor of shape (num_layers, num_heads, seq_len, seq_len)
        layer_idx: Index of the layer to rollout to (inclusive)
        head_aggregation: How to aggregate heads
        
    Returns:
        Rollout attention matrix up to layer_idx
    """
    attention_subset = attention[:layer_idx + 1]
    return compute_rollout(attention_subset, head_aggregation)


def compute_rollout_per_layer(
    attention: np.ndarray,
    head_aggregation: str = "mean"
) -> list:
    """
    Compute attention rollout for each layer progressively.
    
    Args:
        attention: Attention tensor
        head_aggregation: How to aggregate heads
        
    Returns:
        List of rollout matrices, one for each layer
    """
    num_layers = attention.shape[0]
    rollouts = []
    
    for layer_idx in range(num_layers):
        rollout = compute_layer_rollout(attention, layer_idx, head_aggregation)
        rollouts.append(rollout)
    
    return rollouts


def get_token_importance(
    rollout: np.ndarray,
    cls_token_idx: int = 0
) -> np.ndarray:
    """
    Extract token importance scores from rollout matrix.
    
    For classification tasks, we look at attention to/from the [CLS] token.
    
    Args:
        rollout: Rollout attention matrix of shape (seq_len, seq_len)
        cls_token_idx: Index of the [CLS] token (usually 0)
        
    Returns:
        Array of importance scores for each token
    """
    # Get attention flowing from all tokens to [CLS]
    cls_attention = rollout[cls_token_idx, :]
    
    return cls_attention