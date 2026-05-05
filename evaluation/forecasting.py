"""Forecast generation and full-model evaluation.

This module loads saved checkpoints, produces probabilistic forecasts,
and reduces them to the common MAE/RMSE/CRPS/NLL table used in the report.
"""

from __future__ import annotations

import json
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from config import Config
from data.dataset import denormalize, get_dataloaders
from evaluation.metrics import compute_crps, compute_mae, compute_nll_gaussian, compute_rmse
from models.discrete_lstm import DiscreteLSTM
from models.discrete_rnn import DiscreteRNN
from models.discrete_transformer import DiscreteTransformer
from models.gaussian_rnn import GaussianRNN
from quantization.quantizer import Quantizer


def forecast_gaussian(
    model: GaussianRNN,
    x: torch.Tensor,
    config: Config,
    n_samples: int = 200,
) -> dict[str, np.ndarray]:
    """Sample probabilistic forecasts from the Gaussian RNN."""

    device = config.DEVICE
    model.eval()
    with torch.no_grad():
        x = x.to(device)
        mu, log_sigma = model(x)
        sigma = torch.exp(log_sigma)
        # Monte Carlo samples turn the Gaussian parameters into forecast intervals.
        noise = torch.randn(x.size(0), config.PRED_LEN, n_samples, device=device)
        samples = mu.unsqueeze(-1) + sigma.unsqueeze(-1) * noise
        samples_np = samples.cpu().numpy()
        return {
            "mean": samples_np.mean(axis=-1),
            "std": samples_np.std(axis=-1),
            "samples": samples_np,
            "p10": np.quantile(samples_np, 0.10, axis=-1),
            "p50": np.quantile(samples_np, 0.50, axis=-1),
            "p90": np.quantile(samples_np, 0.90, axis=-1),
        }


def forecast_discrete(
    model: nn.Module,
    x_tokens: torch.LongTensor,
    quantizer: Quantizer,
    config: Config,
    n_samples: int = 200,
    temperature: float = 1.0,
    sample_chunk_size: int = 32,
    show_progress: bool = False,
) -> dict[str, np.ndarray]:
    """Sample probabilistic forecasts from a discrete autoregressive model."""

    device = config.DEVICE
    model.eval()
    draws: list[np.ndarray] = []
    with torch.no_grad():
        x_tokens = x_tokens.to(device)
        batch_size = x_tokens.size(0)
        # Chunking keeps autoregressive sampling memory-bounded on CPU.
        chunk_size = max(1, int(sample_chunk_size))
        chunk_starts = range(0, n_samples, chunk_size)
        chunk_iter = (
            tqdm(chunk_starts, desc="    samples", leave=False)
            if show_progress
            else chunk_starts
        )
        for start in chunk_iter:
            current_chunk = min(chunk_size, n_samples - start)
            # Repeat the same context for multiple independent sampled trajectories.
            expanded = x_tokens.repeat_interleave(current_chunk, dim=0)
            sampled_tokens = model.forward_generate(expanded, steps=config.PRED_LEN, temperature=temperature)
            decoded = quantizer.decode_tensor(sampled_tokens).cpu().numpy()
            decoded = decoded.reshape(batch_size, current_chunk, config.PRED_LEN).transpose(0, 2, 1)
            draws.append(decoded)
    samples_np = np.concatenate(draws, axis=-1)
    return {
        "mean": samples_np.mean(axis=-1),
        "std": samples_np.std(axis=-1),
        "samples": samples_np,
        "p10": np.quantile(samples_np, 0.10, axis=-1),
        "p50": np.quantile(samples_np, 0.50, axis=-1),
        "p90": np.quantile(samples_np, 0.90, axis=-1),
    }


def forecast_expected_value(
    model: nn.Module,
    x_tokens: torch.LongTensor,
    quantizer: Quantizer,
    config: Config,
) -> np.ndarray:
    """Compute deterministic expected-value forecasts from a discrete model."""

    device = config.DEVICE
    centers = torch.tensor(quantizer.get_bin_centers(), device=device, dtype=torch.float32)
    current = x_tokens.to(device).clone()
    forecasts: list[torch.Tensor] = []

    model.eval()
    with torch.no_grad():
        for _ in range(config.PRED_LEN):
            # Use exact categorical probabilities instead of drawing a token.
            logits = model(current[:, -config.MAX_SEQ_LEN :])[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
            expected = probs @ centers
            forecasts.append(expected.unsqueeze(1))
            next_token = torch.argmin(
                torch.abs(centers.unsqueeze(0) - expected.unsqueeze(1)),
                dim=-1,
                keepdim=True,
            )
            # Feed back the nearest bin token to stay compatible with token models.
            current = torch.cat([current, next_token.long()], dim=1)

    return torch.cat(forecasts, dim=1).cpu().numpy()


def evaluate_gaussian_model(
    model: GaussianRNN,
    loader: torch.utils.data.DataLoader,
    norm_stats: tuple[float, float],
    config: Config,
    n_samples: int = 200,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate a Gaussian model on a loader using forecasting metrics."""

    mean, std = norm_stats
    all_mean: list[np.ndarray] = []
    all_sigma: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_samples: list[np.ndarray] = []

    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    iterator = islice(loader, max_batches) if max_batches is not None else loader

    model.eval()
    with torch.no_grad():
        for x, y in tqdm(iterator, total=total_batches, desc="  batches"):
            # Sample forecasts for CRPS and quantiles, but use mu/sigma for NLL.
            batch_forecast = forecast_gaussian(model, x.unsqueeze(-1), config, n_samples=n_samples)
            mu, log_sigma = model(x.to(config.DEVICE).unsqueeze(-1))
            sigma = torch.exp(log_sigma).cpu().numpy()

            all_mean.append(denormalize(batch_forecast["mean"], mean, std))
            all_sigma.append((sigma * std).astype(np.float32))
            all_targets.append(denormalize(y.numpy(), mean, std))
            all_samples.append(denormalize(batch_forecast["samples"], mean, std))

    mean_array = np.concatenate(all_mean, axis=0)
    sigma_array = np.concatenate(all_sigma, axis=0)
    target_array = np.concatenate(all_targets, axis=0)
    sample_array = np.concatenate(all_samples, axis=0)

    flat_samples = sample_array.reshape(-1, sample_array.shape[-1])
    flat_targets = target_array.reshape(-1)
    return {
        "mae": compute_mae(mean_array, target_array),
        "rmse": compute_rmse(mean_array, target_array),
        "crps": compute_crps(flat_samples, flat_targets),
        "nll": compute_nll_gaussian(mean_array, sigma_array, target_array),
    }


def evaluate_discrete_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    quantizer: Quantizer,
    norm_stats: tuple[float, float],
    config: Config,
    n_samples: int = 200,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate a discrete model on a loader using forecasting metrics."""

    mean, std = norm_stats
    loss_fn = nn.CrossEntropyLoss()
    all_mean: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_samples: list[np.ndarray] = []
    nlls: list[float] = []
    sample_chunk_size = n_samples
    if config.DEVICE == "cpu":
        # Transformer rollouts are more expensive, so reduce per-call sample fanout on CPU.
        sample_chunk_size = 16 if isinstance(model, DiscreteTransformer) else min(100, n_samples)

    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    iterator = islice(loader, max_batches) if max_batches is not None else loader

    model.eval()
    with torch.no_grad():
        for x, y in tqdm(iterator, total=total_batches, desc="  batches"):
            x = x.to(config.DEVICE)
            y = y.to(config.DEVICE)
            x_tokens = quantizer.encode_tensor(x)
            y_tokens = quantizer.encode_tensor(y)

            # Teacher-forced CE gives the discrete model's token NLL on the test split.
            input_seq = torch.cat([x_tokens, y_tokens[:, :-1]], dim=1)
            logits = model(input_seq[:, -config.MAX_SEQ_LEN :])[:, -config.PRED_LEN :, :]
            nlls.append(float(loss_fn(logits.reshape(-1, config.NUM_BINS), y_tokens.reshape(-1)).item()))

            batch_forecast = forecast_discrete(
                model,
                x_tokens,
                quantizer,
                config,
                n_samples=n_samples,
                sample_chunk_size=sample_chunk_size,
                show_progress=True,
            )
            all_mean.append(denormalize(batch_forecast["mean"], mean, std))
            all_targets.append(denormalize(y.cpu().numpy(), mean, std))
            all_samples.append(denormalize(batch_forecast["samples"], mean, std))

    mean_array = np.concatenate(all_mean, axis=0)
    target_array = np.concatenate(all_targets, axis=0)
    sample_array = np.concatenate(all_samples, axis=0)

    flat_samples = sample_array.reshape(-1, sample_array.shape[-1])
    flat_targets = target_array.reshape(-1)
    return {
        "mae": compute_mae(mean_array, target_array),
        "rmse": compute_rmse(mean_array, target_array),
        "crps": compute_crps(flat_samples, flat_targets),
        "nll": float(np.mean(nlls)),
    }


def _load_gaussian_checkpoint(config: Config) -> GaussianRNN:
    """Load the trained Gaussian RNN checkpoint."""

    model = GaussianRNN(config).to(config.DEVICE)
    checkpoint = torch.load(Path(config.CHECKPOINT_DIR) / "gaussian_rnn_best.pt", map_location=config.DEVICE)
    # Only model weights are needed for evaluation; optimizer state stays unused.
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def _load_discrete_checkpoint(model_name: str, config: Config) -> tuple[nn.Module, Quantizer]:
    """Load a trained discrete model checkpoint and its quantizer."""

    registry = {
        "discrete_rnn": DiscreteRNN,
        "discrete_lstm": DiscreteLSTM,
        "discrete_transformer": DiscreteTransformer,
    }
    checkpoint_path = Path(config.CHECKPOINT_DIR) / f"{model_name}_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    # The registry maps checkpoint names to their concrete architecture classes.
    model = registry[model_name](config).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    quantizer_path = checkpoint.get("quantizer_path") or Path(config.CHECKPOINT_DIR) / (
        f"quantizer_{config.NUM_BINS}_{config.BIN_STRATEGY}.npz"
    )
    # Decode with the exact train-only quantizer saved beside the checkpoint.
    quantizer = Quantizer.load(quantizer_path)
    return model, quantizer


def run_full_evaluation(config: Config) -> dict[str, dict[str, float]]:
    """Load all checkpoints, evaluate them on the test split, and return summary metrics."""

    Config.seed_everything(config.SEED)
    config.ensure_dirs()
    print("Starting full evaluation...")
    print(f"Loading checkpoints from: {config.CHECKPOINT_DIR}")
    print(f"Device: {config.DEVICE}")
    _, _, test_loader, norm_stats = get_dataloaders(config)
    eval_samples = 200
    eval_max_batches = None
    print(f"Forecast samples per batch: {eval_samples}")

    results: dict[str, dict[str, float]] = {}

    # Evaluate baseline first, then the three discrete token models.
    print("\n[1/4] Evaluating GaussianRNN...")
    gaussian_model = _load_gaussian_checkpoint(config)
    results["gaussian_rnn"] = evaluate_gaussian_model(
        gaussian_model,
        test_loader,
        norm_stats,
        config,
        n_samples=eval_samples,
        max_batches=eval_max_batches,
    )
    print(f"  MAE:  {results['gaussian_rnn']['mae']:.4f}")
    print(f"  RMSE: {results['gaussian_rnn']['rmse']:.4f}")
    print(f"  CRPS: {results['gaussian_rnn']['crps']:.4f}")

    for idx, model_name in enumerate(("discrete_rnn", "discrete_lstm", "discrete_transformer"), start=2):
        display_name = {
            "discrete_rnn": "DiscreteRNN",
            "discrete_lstm": "DiscreteLSTM",
            "discrete_transformer": "DiscreteTransformer",
        }[model_name]
        print(f"\n[{idx}/4] Evaluating {display_name}...")
        model, quantizer = _load_discrete_checkpoint(model_name, config)
        results[model_name] = evaluate_discrete_model(
            model,
            test_loader,
            quantizer,
            norm_stats,
            config,
            n_samples=eval_samples,
            max_batches=eval_max_batches,
        )
        print(f"  MAE:  {results[model_name]['mae']:.4f}")
        print(f"  RMSE: {results[model_name]['rmse']:.4f}")
        print(f"  CRPS: {results[model_name]['crps']:.4f}")

    summary_path = Path(config.CHECKPOINT_DIR) / "evaluation_summary.json"
    # Cache final metrics so report generation can reuse them without re-evaluating.
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nEvaluation complete. Saved to checkpoints/evaluation_summary.json")
    return results
