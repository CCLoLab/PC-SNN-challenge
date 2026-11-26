"""Shared digits data and deterministic train/validation/test splits."""
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass
class Dataset:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray


def one_hot(labels: np.ndarray) -> np.ndarray:
    return np.eye(10, dtype=np.float64)[labels]


def load_data(seed: int = 42) -> Dataset:
    digits = load_digits()
    # The documented pixel range is 0..16; no fitted preprocessing statistics.
    x = digits.data.astype(np.float64) / 16.0
    y = digits.target.astype(np.int64)
    train_val, test = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y
    )
    train, val = train_test_split(
        train_val, test_size=0.25, random_state=seed, stratify=y[train_val]
    )
    return Dataset(x[train], y[train], x[val], y[val], x[test], y[test], train, val, test)
