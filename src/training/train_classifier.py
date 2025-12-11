"""
Training loop for text classification models.
"""
from typing import Dict, Optional
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
import pandas as pd

from ..models.model_loader import get_model, get_tokenizer
from ..data.dataset_loader import create_torch_dataset
from ..config import (
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    WARMUP_STEPS,
    WEIGHT_DECAY,
    MODEL_DIR,
    MAX_LENGTH
)
from .eval import evaluate_model


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    num_epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    warmup_steps: int = WARMUP_STEPS,
    weight_decay: float = WEIGHT_DECAY,
    save_path: Optional[str] = None,
    device: Optional[str] = None
) -> tuple:
    """
    Train a text classification model.
    
    Args:
        train_df: Training DataFrame with 'text' and 'label_id' columns
        val_df: Validation DataFrame
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate
        warmup_steps: Number of warmup steps
        weight_decay: Weight decay for regularization
        save_path: Path to save the trained model
        device: Device to train on (cuda/cpu)
        
    Returns:
        Tuple of (trained_model, training_metrics)
    """
    # Set device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model and tokenizer
    print("Loading model and tokenizer...")
    model = get_model(return_attention=False)  # Don't need attention during training
    tokenizer = get_tokenizer()
    model.to(device)
    
    # Create datasets and dataloaders
    print("Creating datasets...")
    train_dataset = create_torch_dataset(train_df, tokenizer, MAX_LENGTH)
    val_dataset = create_torch_dataset(val_df, tokenizer, MAX_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Setup optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    total_steps = len(train_loader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Training loop
    print(f"\nStarting training for {num_epochs} epochs...")
    training_metrics = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": []
    }
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"{'='*50}")
        
        # Training phase
        model.train()
        total_train_loss = 0
        
        progress_bar = tqdm(train_loader, desc="Training")
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            total_train_loss += loss.item()
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            # Update progress bar
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_train_loss = total_train_loss / len(train_loader)
        
        # Validation phase
        val_metrics = evaluate_model(model, val_loader, device)
        
        print(f"\nTrain Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {val_metrics['loss']:.4f}")
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
        
        # Store metrics
        training_metrics["train_loss"].append(avg_train_loss)
        training_metrics["val_loss"].append(val_metrics["loss"])
        training_metrics["val_accuracy"].append(val_metrics["accuracy"])
        
        # Save best model
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            if save_path:
                print(f"Saving best model to {save_path}...")
                model.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)
    
    print(f"\n{'='*50}")
    print("Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"{'='*50}")
    
    return model, training_metrics


def quick_train(
    dataset_path: Optional[str] = None,
    num_epochs: int = 3,
    save_dir: Optional[str] = None
) -> tuple:
    """
    Quick training function that handles data loading automatically.
    
    Args:
        dataset_path: Path to CSV dataset (uses default if None)
        num_epochs: Number of epochs
        save_dir: Directory to save model (uses default if None)
        
    Returns:
        Tuple of (trained_model, training_metrics)
    """
    from ..data.dataset_loader import load_dataset
    from ..config import DATASET_PATH, MODEL_DIR
    
    # Load data
    dataset_path = dataset_path or DATASET_PATH
    print(f"Loading dataset from {dataset_path}...")
    train_df, val_df = load_dataset(dataset_path)
    
    # Set save path
    save_dir = save_dir or str(MODEL_DIR / "trained_model")
    
    # Train model
    model, metrics = train_model(
        train_df=train_df,
        val_df=val_df,
        num_epochs=num_epochs,
        save_path=save_dir
    )
    
    return model, metrics