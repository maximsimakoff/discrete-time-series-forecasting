"""Smoke tests for training loops and checkpointing.

These tests use the compact fixture config to confirm each training loop
runs, records history, writes checkpoints, and saves the paired quantizer.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from config import Config
from data.dataset import get_dataloaders
from models.discrete_lstm import DiscreteLSTM
from models.discrete_rnn import DiscreteRNN
from models.discrete_transformer import DiscreteTransformer
from quantization.quantizer import Quantizer
from training.train_discrete import train_discrete
from training.train_gaussian import train_gaussian


def _fit_test_quantizer(train_loader, config: Config) -> Quantizer:
    """Fit a quantizer on training loader tensors for tests."""

    x_train, y_train = train_loader.dataset.tensors
    quantizer = Quantizer(num_bins=config.NUM_BINS, strategy=config.BIN_STRATEGY)
    # Include both contexts and targets, matching the production discrete trainer.
    quantizer.fit((x_train.reshape(-1).tolist() + y_train.reshape(-1).tolist()))
    return quantizer


def test_gaussian_trains_one_epoch(small_config: Config) -> None:
    """Gaussian training should return a finite history."""

    history = train_gaussian(small_config)
    assert len(history["train_loss"]) >= 1
    assert len(history["val_loss"]) >= 1


def test_discrete_rnn_trains_one_epoch(small_config: Config) -> None:
    """Discrete RNN training should run without crashing."""

    train_loader, val_loader, _, norm_stats = get_dataloaders(small_config)
    quantizer = _fit_test_quantizer(train_loader, small_config)
    history = train_discrete(
        DiscreteRNN(small_config),
        "discrete_rnn",
        small_config,
        quantizer,
        train_loader,
        val_loader,
        norm_stats=norm_stats,
    )
    assert len(history["train_loss"]) >= 1


def test_discrete_lstm_trains_one_epoch(small_config: Config) -> None:
    """Discrete LSTM training should run without crashing."""

    train_loader, val_loader, _, norm_stats = get_dataloaders(small_config)
    quantizer = _fit_test_quantizer(train_loader, small_config)
    history = train_discrete(
        DiscreteLSTM(small_config),
        "discrete_lstm",
        small_config,
        quantizer,
        train_loader,
        val_loader,
        norm_stats=norm_stats,
    )
    assert len(history["train_loss"]) >= 1


def test_discrete_transformer_trains_one_epoch(small_config: Config) -> None:
    """Discrete transformer training should run without crashing."""

    train_loader, val_loader, _, norm_stats = get_dataloaders(small_config)
    quantizer = _fit_test_quantizer(train_loader, small_config)
    history = train_discrete(
        DiscreteTransformer(small_config),
        "discrete_transformer",
        small_config,
        quantizer,
        train_loader,
        val_loader,
        norm_stats=norm_stats,
    )
    assert len(history["train_loss"]) >= 1


def test_checkpoint_saved_and_early_stopping_triggers(small_config: Config) -> None:
    """Flat validation loss should stop early and still save a checkpoint."""

    # LR=0 makes improvement stall, so patience behavior is deterministic.
    config = replace(small_config, NUM_EPOCHS=6, LR=0.0, PATIENCE=1)
    history = train_gaussian(config)
    checkpoint = Path(config.CHECKPOINT_DIR) / "gaussian_rnn_best.pt"
    assert len(history["train_loss"]) < config.NUM_EPOCHS
    assert checkpoint.exists()


def test_quantizer_saved_with_checkpoint(small_config: Config) -> None:
    """Discrete training should persist the fitted quantizer alongside the checkpoint."""

    train_loader, val_loader, _, norm_stats = get_dataloaders(small_config)
    quantizer = _fit_test_quantizer(train_loader, small_config)
    # The checkpoint and NPZ quantizer must both exist for later evaluation.
    _ = train_discrete(
        DiscreteLSTM(small_config),
        "discrete_lstm",
        small_config,
        quantizer,
        train_loader,
        val_loader,
        norm_stats=norm_stats,
    )
    checkpoint_path = Path(small_config.CHECKPOINT_DIR) / "discrete_lstm_best.pt"
    quantizer_path = Path(small_config.CHECKPOINT_DIR) / f"quantizer_{small_config.NUM_BINS}_{small_config.BIN_STRATEGY}.npz"
    assert checkpoint_path.exists()
    assert quantizer_path.exists()
