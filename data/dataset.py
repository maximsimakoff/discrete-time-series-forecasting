"""Dataset helpers for ETTh1 forecasting.

The functions here keep all time-series preprocessing in one place:
load the OT target column, normalize the raw signal, build overlapping
forecast windows, and split those windows without temporal leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import Config


def load_etth1(config: Config) -> pd.Series:
    """Load the target OT series from the ETTh1 CSV file."""

    csv_path = Path(config.DATA_PATH)
    df = pd.read_csv(csv_path)
    # The assignment forecasts only the Oil Temperature target, not all columns.
    if config.TARGET_COL not in df.columns:
        raise KeyError(f"Target column '{config.TARGET_COL}' not found in {csv_path}.")
    return df[config.TARGET_COL].astype(np.float32)


def normalize(series: pd.Series | np.ndarray) -> tuple[np.ndarray, float, float]:
    """Apply z-score normalization and return normalized data with statistics."""

    array = np.asarray(series, dtype=np.float32)
    mean = float(array.mean())
    std = float(array.std())
    if std == 0.0:
        # Avoid division by zero for degenerate synthetic test inputs.
        std = 1.0
    normalized = ((array - mean) / std).astype(np.float32)
    return normalized, mean, std


def denormalize(array: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Invert z-score normalization for an array."""

    return (np.asarray(array, dtype=np.float32) * std + mean).astype(np.float32)


def create_windows(
    array: np.ndarray,
    seq_len: int,
    pred_len: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create chronological sliding windows for context and forecast targets."""

    total_len = seq_len + pred_len
    if len(array) < total_len:
        raise ValueError("Array is too short for the requested sequence and prediction lengths.")

    # Each sample is a contiguous context followed immediately by its target horizon.
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for start in range(0, len(array) - total_len + 1, stride):
        stop = start + seq_len
        pred_stop = stop + pred_len
        xs.append(array[start:stop])
        ys.append(array[stop:pred_stop])
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    config: Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split windows chronologically without crossing raw-series boundaries."""

    n_samples = len(X)
    raw_length = (n_samples - 1) * config.STRIDE + config.SEQ_LEN + config.PRED_LEN
    train_boundary = int(raw_length * config.TRAIN_RATIO)
    val_boundary = train_boundary + int(raw_length * config.VAL_RATIO)

    # Assign by raw-series boundaries so no window straddles a split boundary.
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for idx in range(n_samples):
        start = idx * config.STRIDE
        end = start + config.SEQ_LEN + config.PRED_LEN
        if end <= train_boundary:
            train_indices.append(idx)
        elif start >= train_boundary and end <= val_boundary:
            val_indices.append(idx)
        elif start >= val_boundary:
            test_indices.append(idx)

    X_tr = X[train_indices]
    y_tr = y[train_indices]
    X_va = X[val_indices]
    y_va = y[val_indices]
    X_te = X[test_indices]
    y_te = y[test_indices]
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    pin_memory: bool,
) -> DataLoader:
    """Wrap arrays in a non-shuffled DataLoader."""

    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    # shuffle=False is intentional: temporal ordering must remain inspectable.
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
        drop_last=False,
    )


def get_dataloaders(
    config: Config,
) -> tuple[DataLoader, DataLoader, DataLoader, tuple[float, float]]:
    """Build chronological train, validation, and test DataLoaders plus normalization stats."""

    raw_series = load_etth1(config)
    normalized, mean, std = normalize(raw_series)
    # Normalization statistics are returned for later metric reporting in OT units.
    X, y = create_windows(normalized, config.SEQ_LEN, config.PRED_LEN, config.STRIDE)
    X_tr, y_tr, X_va, y_va, X_te, y_te = train_val_test_split(X, y, config)
    pin_memory = config.DEVICE in {"cuda", "mps"}
    train_loader = _make_loader(X_tr, y_tr, config.BATCH_SIZE, pin_memory)
    val_loader = _make_loader(X_va, y_va, config.BATCH_SIZE, pin_memory)
    test_loader = _make_loader(X_te, y_te, config.BATCH_SIZE, pin_memory)
    return train_loader, val_loader, test_loader, (mean, std)
