"""Training loop for the Gaussian RNN baseline.

The Gaussian baseline keeps the original continuous-valued forecasting
formulation so the discrete token models can be compared against it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import optim
from tqdm import tqdm

from config import Config
from data.dataset import denormalize, get_dataloaders
from evaluation.metrics import compute_mae, compute_rmse
from models.gaussian_rnn import GaussianRNN


def _gaussian_checkpoint_path(config: Config) -> Path:
    """Return the output path for the Gaussian model checkpoint."""

    return Path(config.CHECKPOINT_DIR) / "gaussian_rnn_best.pt"


def _evaluate_gaussian(
    model: GaussianRNN,
    loader: torch.utils.data.DataLoader,
    device: str,
    norm_stats: tuple[float, float],
) -> dict[str, float]:
    """Evaluate the Gaussian model on a validation or test loader."""

    mean, std = norm_stats
    total_loss = 0.0
    total_examples = 0
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for x, y in loader:
            # GaussianRNN expects an explicit scalar feature dimension.
            x = x.to(device).unsqueeze(-1)
            y = y.to(device)
            mu, log_sigma = model(x)
            loss = GaussianRNN.gaussian_nll(mu, log_sigma, y)
            batch_size = x.size(0)
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size

            # Report validation metrics back in original OT units.
            preds.append(denormalize(mu.cpu().numpy(), mean, std))
            targets.append(denormalize(y.cpu().numpy(), mean, std))

    pred_array = np.concatenate(preds, axis=0)
    target_array = np.concatenate(targets, axis=0)
    return {
        "loss": total_loss / max(total_examples, 1),
        "mae": compute_mae(pred_array, target_array),
        "rmse": compute_rmse(pred_array, target_array),
    }


def train_gaussian(config: Config) -> dict[str, Any]:
    """Train the Gaussian RNN model and return the training history."""

    Config.seed_everything(config.SEED)
    config.ensure_dirs()
    device = config.DEVICE
    train_loader, val_loader, _, norm_stats = get_dataloaders(config)
    model = GaussianRNN(config).to(device)
    # Use the same optimizer family and scheduler as the discrete models.
    optimizer = optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.NUM_EPOCHS, 1))

    history: dict[str, list[float] | int] = {
        "train_loss": [],
        "val_loss": [],
        "val_mae": [],
        "val_rmse": [],
    }
    best_val_loss = float("inf")
    best_epoch = -1
    patience_counter = 0
    checkpoint_path = _gaussian_checkpoint_path(config)

    for epoch in range(config.NUM_EPOCHS):
        # Direct multi-step Gaussian forecasting over the full prediction horizon.
        model.train()
        total_train_loss = 0.0
        total_examples = 0
        progress = tqdm(train_loader, desc=f"Gaussian epoch {epoch + 1}/{config.NUM_EPOCHS}", leave=False)
        for x, y in progress:
            x = x.to(device).unsqueeze(-1)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            # Negative log-likelihood trains both mean and uncertainty scale.
            mu, log_sigma = model(x)
            loss = GaussianRNN.gaussian_nll(mu, log_sigma, y)
            loss.backward()
            optimizer.step()

            batch_size = x.size(0)
            total_train_loss += float(loss.item()) * batch_size
            total_examples += batch_size
            progress.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = total_train_loss / max(total_examples, 1)
        val_metrics = _evaluate_gaussian(model, val_loader, device, norm_stats)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_mae"].append(val_metrics["mae"])
        history["val_rmse"].append(val_metrics["rmse"])

        if val_metrics["loss"] < best_val_loss - 1e-6:
            # Save the best validation model for the final baseline comparison.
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
                    "quantizer_path": None,
                },
                checkpoint_path,
            )
        else:
            patience_counter += 1

        if patience_counter >= config.PATIENCE:
            # Stop when validation NLL stops improving.
            break

    history["best_epoch"] = best_epoch
    return history


def main() -> None:
    """Train the Gaussian baseline from the command line."""

    config = Config()
    history = train_gaussian(config)
    print(
        "GaussianRNN best epoch:",
        history["best_epoch"],
        "best val loss:",
        min(history["val_loss"]) if history["val_loss"] else float("nan"),
    )


if __name__ == "__main__":
    main()
