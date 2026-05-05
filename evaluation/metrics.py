"""Metric utilities for deterministic and probabilistic forecasts.

These helpers keep evaluation independent of model architecture: arrays
from Gaussian and discrete forecasts are reduced to the same MAE, RMSE,
CRPS, and NLL summaries.
"""

from __future__ import annotations

import numpy as np


def compute_mae(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute mean absolute error."""

    # Cast once so metric behavior is consistent across tensors and arrays.
    pred_array = np.asarray(pred, dtype=np.float32)
    target_array = np.asarray(target, dtype=np.float32)
    return float(np.mean(np.abs(pred_array - target_array)))


def compute_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute root mean squared error."""

    pred_array = np.asarray(pred, dtype=np.float32)
    target_array = np.asarray(target, dtype=np.float32)
    return float(np.sqrt(np.mean((pred_array - target_array) ** 2)))


def compute_crps(samples: np.ndarray, target: np.ndarray) -> float:
    """Estimate the CRPS with Monte Carlo samples."""

    # Expected shape is one row per forecasted scalar and one column per draw.
    sample_array = np.asarray(samples, dtype=np.float32)
    target_array = np.asarray(target, dtype=np.float32)
    if sample_array.ndim != 2:
        raise ValueError("samples must have shape (N, num_samples).")
    if target_array.ndim != 1:
        raise ValueError("target must have shape (N,).")

    if sample_array.shape[1] > 200:
        # Cap the pairwise-style estimate to the project sampling budget.
        sample_array = sample_array[:, :200]

    # Sorted-sample identity avoids explicitly forming all sample pairs.
    sorted_samples = np.sort(sample_array, axis=1)
    num_samples = sorted_samples.shape[1]
    weights = (2 * np.arange(1, num_samples + 1, dtype=np.float32) - num_samples - 1.0)[None, :]

    term1 = np.mean(np.abs(sorted_samples - target_array[:, None]), axis=1)
    term2 = np.sum(sorted_samples * weights, axis=1) / float(num_samples**2)
    return float(np.mean(term1 - term2))


def compute_nll_gaussian(mu: np.ndarray, sigma: np.ndarray, target: np.ndarray) -> float:
    """Compute Gaussian negative log-likelihood."""

    mu_array = np.asarray(mu, dtype=np.float32)
    # Clamp sigma so log and division stay finite even for overconfident outputs.
    sigma_array = np.clip(np.asarray(sigma, dtype=np.float32), 1e-6, None)
    target_array = np.asarray(target, dtype=np.float32)
    nll = np.log(sigma_array) + 0.5 * ((target_array - mu_array) / sigma_array) ** 2
    return float(np.mean(nll))
