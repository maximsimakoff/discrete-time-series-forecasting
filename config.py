"""Project configuration.

This module centralizes the assignment settings so preprocessing,
training, evaluation, and report generation use the same sequence
lengths, quantization settings, model dimensions, and output paths.
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, List

import numpy as np
import torch


@dataclass
class Config:
    """Container for project-wide hyperparameters and paths."""

    # Dataset and split settings: ETTh1 is processed chronologically.
    DATA_PATH: str = "./data/ETTh1.csv"
    TARGET_COL: str = "OT"
    TRAIN_RATIO: float = 0.7
    VAL_RATIO: float = 0.1

    # Forecasting task definition: 96 observed steps predict 24 future steps.
    SEQ_LEN: int = 96
    PRED_LEN: int = 24
    STRIDE: int = 1

    # Discrete-token setup used by the language-model-style forecasters.
    NUM_BINS: int = 128
    BIN_STRATEGY: str = "uniform"

    # Shared architecture defaults for the discrete RNN, LSTM, and Transformer.
    EMBED_DIM: int = 64
    HIDDEN_DIM: int = 128
    NUM_LAYERS: int = 2
    NHEAD: int = 4
    DIM_FEEDFORWARD: int = 256
    DROPOUT: float = 0.1
    MAX_SEQ_LEN: int = 512

    BATCH_SIZE: int = 64
    NUM_EPOCHS: int = 50
    LR: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    PATIENCE: int = 10
    SEED: int = 42

    # Prefer accelerators when available, but keep CPU as the portable fallback.
    DEVICE: str = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    # Bonus experiment grids used by report generation.
    BIN_SIZES: List[int] = field(default_factory=lambda: [64, 128, 256])
    TEMPERATURES: List[float] = field(default_factory=lambda: [0.5, 1.0, 1.5, 2.0])

    # All persistent artifacts are kept under these repo-local folders.
    CHECKPOINT_DIR: str = "./checkpoints"
    FIGURES_DIR: str = "./report/figures"

    @staticmethod
    def seed_everything(seed: int) -> None:
        """Seed Python, NumPy, and PyTorch for reproducibility."""

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Python hashing can otherwise introduce run-to-run ordering variation.
        os.environ["PYTHONHASHSEED"] = str(seed)

    def ensure_dirs(self) -> None:
        """Create output directories required by the project."""

        Path(self.CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.FIGURES_DIR).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation of the config."""

        return asdict(self)
