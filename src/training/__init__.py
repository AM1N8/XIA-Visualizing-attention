"""Training and evaluation utilities."""
from .train_classifier import train_model
from .eval import evaluate_model, compute_metrics

__all__ = ["train_model", "evaluate_model", "compute_metrics"]