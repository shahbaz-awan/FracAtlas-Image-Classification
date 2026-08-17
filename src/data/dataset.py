"""
Shared dataset loading and splitting logic.

Both train.py and evaluate.py import `load_splits()` from here so they see
the exact same train/val/test split (same file list, same random_state) -
evaluate.py must score the held-out test set that train.py never saw.
"""
import os
from typing import List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42


def collect_image_paths(dataset_root: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (image_paths, labels) for the Fractured / Non_fractured class folders."""
    fractured_dir = os.path.join(dataset_root, "Fractured")
    non_fractured_dir = os.path.join(dataset_root, "Non_fractured")

    paths: List[str] = []
    labels: List[int] = []

    for img in sorted(os.listdir(fractured_dir)):
        if img.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append(os.path.join(fractured_dir, img))
            labels.append(1)

    for img in sorted(os.listdir(non_fractured_dir)):
        if img.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append(os.path.join(non_fractured_dir, img))
            labels.append(0)

    return np.array(paths), np.array(labels, dtype=np.int32)


def load_splits(dataset_root: str, seed: int = RANDOM_SEED):
    """
    70/10/20 stratified train/val/test split, seeded for reproducibility.
    Returns (X_train, y_train, X_val, y_val, X_test, y_test).
    """
    paths, labels = collect_image_paths(dataset_root)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        paths, labels, test_size=0.2, random_state=seed, stratify=labels
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.125, random_state=seed, stratify=y_trainval
    )

    return X_train, y_train, X_val, y_val, X_test, y_test
