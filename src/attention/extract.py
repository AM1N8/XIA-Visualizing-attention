"""
Attention extraction utilities for transformer models.
"""
from typing import Tuple, List
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def extract_attention(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    text: str,
    return_tokens: bool = True
) -> Tuple[List[str], np.ndarray]:
    """
    Extract attention weights from a transformer model for a given text.
    
    Args:
        model: Transformer model with output_attentions=True
        tokenizer: Corresponding tokenizer
        text: Input text to analyze
        return_tokens: Whether to return decoded tokens
        
    Returns:
        Tuple of:
            - List of tokens (strings)
            - Attention tensor of shape (num_layers, num_heads, seq_len, seq_len)
    
    Example:
        >>> model = get_model(return_attention=True)
        >>> tokenizer = get_tokenizer()
        >>> tokens, attention = extract_attention(model, tokenizer, "Hello world!")
        >>> print(attention.shape)  # (6, 12, seq_len, seq_len) for DistilBERT
    """
    model.eval()
    
    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )
    
    # Get model outputs with attention
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
    
    # Extract attention weights
    # outputs.attentions is a tuple of attention tensors, one per layer
    # Each has shape: (batch_size, num_heads, seq_len, seq_len)
    attentions = outputs.attentions
    
    # Stack all layers: (num_layers, batch_size, num_heads, seq_len, seq_len)
    attention_tensor = torch.stack(attentions)
    
    # Remove batch dimension: (num_layers, num_heads, seq_len, seq_len)
    attention_tensor = attention_tensor.squeeze(1)
    
    # Convert to numpy
    attention_array = attention_tensor.cpu().numpy()
    
    # Get tokens
    if return_tokens:
        input_ids = inputs["input_ids"][0]
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
    else:
        tokens = []
    
    return tokens, attention_array


def extract_attention_batch(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    texts: List[str]
) -> Tuple[List[List[str]], List[np.ndarray]]:
    """
    Extract attention for a batch of texts.
    
    Args:
        model: Transformer model with output_attentions=True
        tokenizer: Corresponding tokenizer
        texts: List of input texts
        
    Returns:
        Tuple of:
            - List of token lists (one per text)
            - List of attention arrays (one per text)
    """
    all_tokens = []
    all_attentions = []
    
    for text in texts:
        tokens, attention = extract_attention(model, tokenizer, text)
        all_tokens.append(tokens)
        all_attentions.append(attention)
    
    return all_tokens, all_attentions


def get_attention_summary(attention: np.ndarray) -> dict:
    """
    Get summary statistics for attention tensor.
    
    Args:
        attention: Attention array of shape (num_layers, num_heads, seq_len, seq_len)
        
    Returns:
        Dictionary with summary statistics
    """
    num_layers, num_heads, seq_len, _ = attention.shape
    
    return {
        "num_layers": num_layers,
        "num_heads": num_heads,
        "sequence_length": seq_len,
        "mean_attention": float(attention.mean()),
        "std_attention": float(attention.std()),
        "min_attention": float(attention.min()),
        "max_attention": float(attention.max())
    }