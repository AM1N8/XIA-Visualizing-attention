"""
Dataset loading and preprocessing utilities.
"""
from typing import Tuple, Dict, List
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from pathlib import Path

from ..config import DATASET_PATH, TRAIN_SPLIT, RANDOM_SEED


def load_dataset(
    dataset_path: Path = DATASET_PATH,
    train_split: float = TRAIN_SPLIT,
    random_seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and split dataset into train and validation sets.
    
    Args:
        dataset_path: Path to the CSV dataset file
        train_split: Proportion of data for training (0-1)
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_df, val_df) DataFrames
    """
    df = pd.read_csv(dataset_path)
    
    # Ensure required columns exist
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset must contain 'text' and 'label' columns")
    
    # Convert labels to binary (0, 1)
    label_map = {label: idx for idx, label in enumerate(df["label"].unique())}
    df["label_id"] = df["label"].map(label_map)
    
    # Split dataset
    train_df, val_df = train_test_split(
        df,
        train_size=train_split,
        random_state=random_seed,
        stratify=df["label_id"]
    )
    
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


class TextClassificationDataset(Dataset):
    """PyTorch Dataset for text classification."""
    
    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 128
    ):
        """
        Initialize dataset.
        
        Args:
            texts: List of text strings
            labels: List of integer labels
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single item from the dataset.
        
        Args:
            idx: Index of the item
            
        Returns:
            Dictionary with input_ids, attention_mask, and labels
        """
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(label, dtype=torch.long)
        }


def create_torch_dataset(
    df: pd.DataFrame,
    tokenizer,
    max_length: int = 128
) -> TextClassificationDataset:
    """
    Create a PyTorch Dataset from a DataFrame.
    
    Args:
        df: DataFrame with 'text' and 'label_id' columns
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
        
    Returns:
        TextClassificationDataset instance
    """
    texts = df["text"].tolist()
    labels = df["label_id"].tolist()
    
    return TextClassificationDataset(texts, labels, tokenizer, max_length)