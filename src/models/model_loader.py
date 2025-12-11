"""
Model and tokenizer loading utilities.
"""
from typing import Dict, List
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BatchEncoding
)

from ..config import MODEL_NAME, NUM_LABELS, MAX_LENGTH


def get_tokenizer(model_name: str = MODEL_NAME) -> AutoTokenizer:
    """
    Load and return the tokenizer for the specified model.
    
    Args:
        model_name: HuggingFace model name or path
        
    Returns:
        AutoTokenizer instance
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer


def get_model(
    model_name: str = MODEL_NAME,
    num_labels: int = NUM_LABELS,
    return_attention: bool = True
) -> AutoModelForSequenceClassification:
    """
    Load and return the model for sequence classification.
    
    Args:
        model_name: HuggingFace model name or path
        num_labels: Number of classification labels
        return_attention: Whether to output attention weights
        
    Returns:
        AutoModelForSequenceClassification instance configured to output attentions
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        output_attentions=return_attention,
        attn_implementation="eager"
    )
    
    # Ensure attention output is enabled
    model.config.output_attentions = return_attention
    model.config.attn_implementation = "eager"
    
    return model


def tokenize_batch(
    texts: List[str],
    tokenizer: AutoTokenizer,
    max_length: int = MAX_LENGTH,
    return_tensors: str = "pt"
) -> BatchEncoding:
    """
    Tokenize a batch of texts.
    
    Args:
        texts: List of text strings to tokenize
        tokenizer: HuggingFace tokenizer instance
        max_length: Maximum sequence length
        return_tensors: Format of returned tensors ('pt' for PyTorch)
        
    Returns:
        BatchEncoding with input_ids, attention_mask, etc.
    """
    encoding = tokenizer(
        texts,
        add_special_tokens=True,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors=return_tensors
    )
    
    return encoding