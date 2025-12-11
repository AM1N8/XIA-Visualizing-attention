"""
Classification head utilities and helper functions.
"""
from typing import Dict, Tuple
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification


def get_prediction(
    model: AutoModelForSequenceClassification,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor
) -> Tuple[int, float]:
    """
    Get prediction and confidence for a single input.
    
    Args:
        model: Trained classification model
        input_ids: Tokenized input IDs
        attention_mask: Attention mask for the input
        
    Returns:
        Tuple of (predicted_label, confidence_score)
    """
    model.eval()
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids.unsqueeze(0),
            attention_mask=attention_mask.unsqueeze(0)
        )
        
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        
        predicted_label = torch.argmax(probs, dim=-1).item()
        confidence = probs[0, predicted_label].item()
    
    return predicted_label, confidence


def freeze_base_model(model: AutoModelForSequenceClassification) -> None:
    """
    Freeze all parameters except the classification head.
    Useful for efficient fine-tuning.
    
    Args:
        model: Model to freeze
    """
    # Freeze all base model parameters
    for name, param in model.named_parameters():
        if "classifier" not in name and "pre_classifier" not in name:
            param.requires_grad = False


def unfreeze_layers(
    model: AutoModelForSequenceClassification,
    num_layers: int = 2
) -> None:
    """
    Unfreeze the last N transformer layers for fine-tuning.
    
    Args:
        model: Model to unfreeze
        num_layers: Number of last layers to unfreeze
    """
    # For DistilBERT
    if hasattr(model, "distilbert"):
        layers = model.distilbert.transformer.layer
        for layer in layers[-num_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
    
    # For BERT
    elif hasattr(model, "bert"):
        layers = model.bert.encoder.layer
        for layer in layers[-num_layers:]:
            for param in layer.parameters():
                param.requires_grad = True