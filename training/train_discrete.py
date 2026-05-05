"""Training loop for discrete sequence models.

This module trains the token-based RNN, LSTM, and Transformer using
teacher-forced next-token cross-entropy, then saves the best checkpoint
and the exact quantizer needed to decode predictions later.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn, optim
from tqdm import tqdm

from config import Config
from data.dataset import denormalize, get_dataloaders
from evaluation.metrics import compute_mae, compute_rmse
from models.discrete_lstm import DiscreteLSTM
from models.discrete_rnn import DiscreteRNN
from models.discrete_transformer import DiscreteTransformer
from quantization.quantizer import Quantizer


def _discrete_checkpoint_path(config: Config, model_name: str) -> Path:
    """Return the output path for a discrete model checkpoint."""

    return Path(config.CHECKPOINT_DIR) / f"{model_name}_best.pt"


def _quantizer_path(config: Config) -> Path:
    """Return the standard checkpoint path for the fitted quantizer."""

    return Path(config.CHECKPOINT_DIR) / f"quantizer_{config.NUM_BINS}_{config.BIN_STRATEGY}.npz"


def _build_model(model_name: str, config: Config) -> nn.Module:
    """Construct a discrete model by name."""

    # Keep model selection centralized so scripts can refer to stable string names.
    registry = {
        "discrete_rnn": DiscreteRNN,
        "discrete_lstm": DiscreteLSTM,
        "discrete_transformer": DiscreteTransformer,
    }
    if model_name not in registry:
        raise KeyError(f"Unknown model name: {model_name}")
    return registry[model_name](config)


def _prepare_inputs(x_tokens: torch.LongTensor, y_tokens: torch.LongTensor) -> torch.LongTensor:
    """Build the teacher-forced decoder input sequence."""

    # Targets are shifted right so the model predicts y_t from context plus y_<t.
    return torch.cat([x_tokens, y_tokens[:, :-1]], dim=1)


def _expected_value_forecast(
    model: nn.Module,
    x_tokens: torch.LongTensor,
    quantizer: Quantizer,
    config: Config,
) -> torch.Tensor:
    """Compute deterministic expected-value forecasts from a discrete model."""

    centers = torch.tensor(quantizer.get_bin_centers(), device=x_tokens.device, dtype=torch.float32)
    current = x_tokens.clone()
    forecasts: list[torch.Tensor] = []

    model.eval()
    with torch.no_grad():
        for _ in range(config.PRED_LEN):
            # Convert the categorical distribution to a continuous expected value.
            model_input = current[:, -config.MAX_SEQ_LEN :]
            logits = model(model_input)[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
            expected = probs @ centers
            forecasts.append(expected.unsqueeze(1))
            next_token = torch.argmin(
                torch.abs(centers.unsqueeze(0) - expected.unsqueeze(1)),
                dim=-1,
                keepdim=True,
            )
            # Feed the nearest token back in so the rollout remains autoregressive.
            current = torch.cat([current, next_token.long()], dim=1)

    return torch.cat(forecasts, dim=1)


def _evaluate_discrete(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    quantizer: Quantizer,
    config: Config,
    norm_stats: tuple[float, float],
) -> dict[str, float]:
    """Evaluate a discrete model with cross-entropy and decoded regression metrics."""

    loss_fn = nn.CrossEntropyLoss()
    device = config.DEVICE
    mean, std = norm_stats
    total_loss = 0.0
    total_examples = 0
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            # Validation computes both CE on tokens and decoded point metrics.
            x_tokens = quantizer.encode_tensor(x)
            y_tokens = quantizer.encode_tensor(y)
            input_seq = _prepare_inputs(x_tokens, y_tokens)
            logits = model(input_seq[:, -config.MAX_SEQ_LEN :])[:, -config.PRED_LEN :, :]
            loss = loss_fn(logits.reshape(-1, config.NUM_BINS), y_tokens.reshape(-1))
            batch_size = x.size(0)
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size

            forecast = _expected_value_forecast(model, x_tokens, quantizer, config).cpu().numpy()
            preds.append(denormalize(forecast, mean, std))
            targets.append(denormalize(y.cpu().numpy(), mean, std))

    pred_array = np.concatenate(preds, axis=0)
    target_array = np.concatenate(targets, axis=0)
    return {
        "loss": total_loss / max(total_examples, 1),
        "mae": compute_mae(pred_array, target_array),
        "rmse": compute_rmse(pred_array, target_array),
    }


def train_discrete(
    model: nn.Module,
    model_name: str,
    config: Config,
    quantizer: Quantizer,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    norm_stats: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Train a discrete next-token model and return its training history."""

    Config.seed_everything(config.SEED)
    config.ensure_dirs()
    quantizer_file = _quantizer_path(config)
    if not quantizer_file.exists():
        # Checkpoints must be paired with the fitted train-only quantizer.
        quantizer.save(quantizer_file)

    device = config.DEVICE
    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.NUM_EPOCHS, 1))
    stats = norm_stats if norm_stats is not None else (0.0, 1.0)

    history: dict[str, list[float] | int] = {
        "train_loss": [],
        "val_loss": [],
        "val_mae": [],
        "val_rmse": [],
    }
    best_val_loss = float("inf")
    best_epoch = -1
    patience_counter = 0
    checkpoint_path = _discrete_checkpoint_path(config, model_name)

    for epoch in range(config.NUM_EPOCHS):
        # Each epoch uses teacher forcing over context plus previous target tokens.
        model.train()
        total_train_loss = 0.0
        total_examples = 0
        progress = tqdm(train_loader, desc=f"{model_name} epoch {epoch + 1}/{config.NUM_EPOCHS}", leave=False)
        for x, y in progress:
            x = x.to(device)
            y = y.to(device)
            x_tokens = quantizer.encode_tensor(x)
            y_tokens = quantizer.encode_tensor(y)
            input_seq = _prepare_inputs(x_tokens, y_tokens)

            optimizer.zero_grad(set_to_none=True)
            logits = model(input_seq[:, -config.MAX_SEQ_LEN :])[:, -config.PRED_LEN :, :]
            loss = loss_fn(logits.reshape(-1, config.NUM_BINS), y_tokens.reshape(-1))
            loss.backward()
            optimizer.step()

            batch_size = x.size(0)
            total_train_loss += float(loss.item()) * batch_size
            total_examples += batch_size
            progress.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = total_train_loss / max(total_examples, 1)
        val_metrics = _evaluate_discrete(model, val_loader, quantizer, config, stats)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_mae"].append(val_metrics["mae"])
        history["val_rmse"].append(val_metrics["rmse"])

        if val_metrics["loss"] < best_val_loss - 1e-6:
            # Persist only the best validation checkpoint for final evaluation.
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch,
                    "config": config.to_dict(),
                    "metrics": {
                        "best_val_loss": best_val_loss,
                        "best_val_mae": val_metrics["mae"],
                        "best_val_rmse": val_metrics["rmse"],
                    },
                    "history": history,
                    "quantizer_path": str(quantizer_file),
                },
                checkpoint_path,
            )
        else:
            patience_counter += 1

        if patience_counter >= config.PATIENCE:
            # Early stopping prevents later overfitting or wasted epochs.
            break

    history["best_epoch"] = best_epoch
    return history


def _fit_quantizer_from_train_loader(train_loader: torch.utils.data.DataLoader, config: Config) -> Quantizer:
    """Fit a quantizer using continuous values from the training loader only."""

    x_train, y_train = train_loader.dataset.tensors
    # The quantizer sees training contexts and targets only; val/test remain unseen.
    values = torch.cat([x_train.reshape(-1), y_train.reshape(-1)], dim=0).cpu().numpy()
    quantizer = Quantizer(num_bins=config.NUM_BINS, strategy=config.BIN_STRATEGY)
    quantizer.fit(values)
    quantizer.save(_quantizer_path(config))
    return quantizer


def run_all_discrete(config: Config) -> dict[str, dict[str, Any]]:
    """Train all discrete models and return their histories."""

    Config.seed_everything(config.SEED)
    config.ensure_dirs()
    train_loader, val_loader, _, norm_stats = get_dataloaders(config)
    quantizer = _fit_quantizer_from_train_loader(train_loader, config)

    histories: dict[str, dict[str, Any]] = {}
    # Train the three discrete architectures against the same fitted quantizer.
    for model_name in ("discrete_rnn", "discrete_lstm", "discrete_transformer"):
        model = _build_model(model_name, config)
        histories[model_name] = train_discrete(
            model,
            model_name,
            config,
            quantizer,
            train_loader,
            val_loader,
            norm_stats=norm_stats,
        )
    return histories


def main() -> None:
    """Train all discrete models from the command line."""

    config = Config()
    histories = run_all_discrete(config)
    for model_name, history in histories.items():
        best_loss = min(history["val_loss"]) if history["val_loss"] else float("nan")
        print(model_name, "best epoch:", history["best_epoch"], "best val loss:", best_loss)


if __name__ == "__main__":
    main()
