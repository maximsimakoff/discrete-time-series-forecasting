"""Pytest fixtures for Project 3.

Fixtures keep tests fast by using a tiny synthetic ETTh1-like file and a
small CPU config instead of the full training/evaluation configuration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import Config


def write_synthetic_csv(path: Path, n_rows: int = 400) -> Path:
    """Write a compact ETTh1-like CSV file for fast tests."""

    t = np.arange(n_rows, dtype=np.float32)
    # Preserve the real ETTh1 column names so loader code is exercised unchanged.
    data = pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n_rows, freq="h"),
            "HUFL": 10.0 + 0.1 * np.sin(t / 5.0),
            "HULL": 8.0 + 0.2 * np.cos(t / 7.0),
            "MUFL": 6.0 + 0.15 * np.sin(t / 9.0),
            "MULL": 5.0 + 0.1 * np.cos(t / 11.0),
            "LUFL": 4.0 + 0.05 * np.sin(t / 13.0),
            "LULL": 3.0 + 0.05 * np.cos(t / 17.0),
            "OT": 20.0 + 1.5 * np.sin(t / 12.0) + 0.5 * np.cos(t / 18.0) + 0.002 * t,
        }
    )
    data.to_csv(path, index=False)
    return path


@pytest.fixture()
def project_root() -> Path:
    """Return the repository root path."""

    # Tests use this for checking checked-in artifacts such as data/ETTh1.csv.
    return Path(__file__).resolve().parents[1]


@pytest.fixture()
def small_config(tmp_path: Path) -> Config:
    """Return a compact CPU-only config for fast unit tests."""

    data_path = write_synthetic_csv(tmp_path / "mini_etth1.csv")
    # Tiny dimensions make training smoke tests finish quickly while preserving APIs.
    return Config(
        DATA_PATH=str(data_path),
        SEQ_LEN=24,
        PRED_LEN=6,
        STRIDE=1,
        NUM_BINS=32,
        EMBED_DIM=16,
        HIDDEN_DIM=32,
        NUM_LAYERS=1,
        NHEAD=4,
        DIM_FEEDFORWARD=64,
        DROPOUT=0.0,
        MAX_SEQ_LEN=64,
        BATCH_SIZE=8,
        NUM_EPOCHS=2,
        LR=1e-2,
        WEIGHT_DECAY=0.0,
        PATIENCE=1,
        SEED=123,
        DEVICE="cpu",
        CHECKPOINT_DIR=str(tmp_path / "checkpoints"),
        FIGURES_DIR=str(tmp_path / "figures"),
    )
