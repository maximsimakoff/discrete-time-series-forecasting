"""Tests for the ETTh1 data pipeline.

These tests guard the assignment's no-leakage preprocessing requirements:
real ETTh1 loading, invertible normalization, window shapes, and
chronological splits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from config import Config
from data.dataset import create_windows, denormalize, get_dataloaders, load_etth1, normalize, train_val_test_split


def test_etth1_loads(project_root) -> None:
    """CSV loading should expose the OT column."""

    # Use the checked-in ETTh1 file rather than the synthetic fixture here.
    config = Config(DATA_PATH=str(project_root / "data" / "ETTh1.csv"), DEVICE="cpu")
    series = load_etth1(config)
    assert len(series) > 0
    assert series.dtype == np.float32


def test_normalize_invertible() -> None:
    """Denormalization should recover the original signal."""

    array = np.linspace(-3.0, 4.0, 200, dtype=np.float32)
    normalized, mean, std = normalize(array)
    reconstructed = denormalize(normalized, mean, std)
    assert np.allclose(reconstructed, array, atol=1e-5)


def test_windows_shape(small_config: Config) -> None:
    """Windowing should produce the configured input and target widths."""

    array = np.arange(200, dtype=np.float32)
    X, y = create_windows(array, small_config.SEQ_LEN, small_config.PRED_LEN, small_config.STRIDE)
    assert X.shape[1] == small_config.SEQ_LEN
    assert y.shape[1] == small_config.PRED_LEN


def test_no_future_leakage(small_config: Config) -> None:
    """Chronological splits should not overlap across boundaries."""

    # Monotonic toy data makes leakage visible through simple value comparisons.
    array = np.arange(300, dtype=np.float32)
    X, y = create_windows(array, small_config.SEQ_LEN, small_config.PRED_LEN, small_config.STRIDE)
    X_tr, y_tr, X_va, y_va, X_te, y_te = train_val_test_split(X, y, small_config)
    assert y_tr[-1, -1] < X_va[0, 0]
    assert y_va[-1, -1] < X_te[0, 0]


def test_dataloader_batch_shapes(small_config: Config) -> None:
    """Dataloaders should yield correctly shaped context and target tensors."""

    train_loader, _, _, _ = get_dataloaders(small_config)
    x, y = next(iter(train_loader))
    assert x.shape == torch.Size([small_config.BATCH_SIZE, small_config.SEQ_LEN])
    assert y.shape == torch.Size([small_config.BATCH_SIZE, small_config.PRED_LEN])


def test_real_data_row_count(project_root) -> None:
    """The checked-in ETTh1 dataset should be the real dataset, not a toy placeholder."""

    config = Config(DATA_PATH=str(project_root / "data" / "ETTh1.csv"), DEVICE="cpu")
    series = load_etth1(config)
    assert len(series) > 10000


def test_chronological_split(project_root) -> None:
    """The raw train boundary should preserve chronological ordering by date."""

    # Date ordering is checked on the original CSV to catch accidental shuffling.
    config = Config(DATA_PATH=str(project_root / "data" / "ETTh1.csv"), DEVICE="cpu")
    df = pd.read_csv(project_root / "data" / "ETTh1.csv", parse_dates=["date"])
    train_boundary = int(len(df) * config.TRAIN_RATIO)
    assert df["date"].iloc[train_boundary - 1] < df["date"].iloc[train_boundary]
