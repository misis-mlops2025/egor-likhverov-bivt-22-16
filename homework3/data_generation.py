from typing import Tuple
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from homework3.config import DataConfig


def generate_dataset(config: DataConfig, output_dir: str = "data/raw") -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic classification dataset.

    Args:
        config: Configuration for dataset generation
        output_dir: Directory to save the raw dataset

    Returns:
        Tuple of features (X) and labels (y)
    """
    x, y = make_classification(
        n_samples=config.n_samples,
        n_features=config.n_features,
        n_informative=config.n_informative,
        n_redundant=config.n_redundant,
        n_classes=config.n_classes,
        random_state=config.random_state,
    )
    
    # Save raw dataset
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save as CSV for better tracking
    features_df = pd.DataFrame(x, columns=[f"feature_{i}" for i in range(x.shape[1])])
    labels_df = pd.DataFrame(y, columns=["target"])
    
    features_df.to_csv(output_path / "features.csv", index=False)
    labels_df.to_csv(output_path / "labels.csv", index=False)
    
    return x, y


def split_dataset(
    x: np.ndarray, y: np.ndarray, config: DataConfig, output_dir: str = "data/processed"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset into train and test sets.

    Args:
        X: Features
        y: Labels
        config: Configuration with test_size parameter
        output_dir: Directory to save the split datasets

    Returns:
        Tuple of X_train, X_test, y_train, y_test
    """
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=config.test_size, random_state=config.random_state
    )
    
    # Save split datasets
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save train set
    train_features = pd.DataFrame(x_train, columns=[f"feature_{i}" for i in range(x_train.shape[1])])
    train_labels = pd.DataFrame(y_train, columns=["target"])
    train_features.to_csv(output_path / "train_features.csv", index=False)
    train_labels.to_csv(output_path / "train_labels.csv", index=False)
    
    # Save test set
    test_features = pd.DataFrame(x_test, columns=[f"feature_{i}" for i in range(x_test.shape[1])])
    test_labels = pd.DataFrame(y_test, columns=["target"])
    test_features.to_csv(output_path / "test_features.csv", index=False)
    test_labels.to_csv(output_path / "test_labels.csv", index=False)
    
    return x_train, x_test, y_train, y_test
