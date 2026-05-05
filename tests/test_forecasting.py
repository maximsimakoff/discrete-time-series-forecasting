"""Tests for probabilistic forecasting helpers.

Forecasting tests exercise the shared output dictionary contract used by
report generation: means, samples, quantiles, CRPS inputs, and decoding.
"""

from __future__ import annotations

import numpy as np
import torch

from data.dataset import get_dataloaders
from data.dataset import denormalize
from evaluation.forecasting import forecast_discrete, forecast_expected_value, forecast_gaussian
from evaluation.metrics import compute_crps
from models.discrete_lstm import DiscreteLSTM
from models.gaussian_rnn import GaussianRNN
from quantization.quantizer import Quantizer


def _forecast_fixture(small_config):
    """Create lightweight forecasting objects for tests."""

    # Build untrained models; these tests validate mechanics, not accuracy.
    train_loader, _, _, _ = get_dataloaders(small_config)
    x_batch, _ = next(iter(train_loader))
    x_batch = x_batch[:4]
    gaussian_model = GaussianRNN(small_config)
    discrete_model = DiscreteLSTM(small_config)
    x_train, y_train = train_loader.dataset.tensors
    quantizer = Quantizer(num_bins=small_config.NUM_BINS, strategy=small_config.BIN_STRATEGY)
    # Fit on the synthetic train tensors to mirror the production train-only path.
    quantizer.fit(torch.cat([x_train.reshape(-1), y_train.reshape(-1)]).numpy())
    x_tokens = quantizer.encode_tensor(x_batch)
    return gaussian_model, discrete_model, quantizer, x_batch, x_tokens


def test_forecast_gaussian_keys(small_config) -> None:
    """Gaussian forecast output should contain the expected keys."""

    gaussian_model, _, _, x_batch, _ = _forecast_fixture(small_config)
    result = forecast_gaussian(gaussian_model, x_batch.unsqueeze(-1), small_config, n_samples=32)
    assert {"mean", "std", "samples", "p10", "p50", "p90"} <= set(result)


def test_forecast_discrete_keys(small_config) -> None:
    """Discrete forecast output should contain the expected keys."""

    _, discrete_model, quantizer, _, x_tokens = _forecast_fixture(small_config)
    result = forecast_discrete(discrete_model, x_tokens, quantizer, small_config, n_samples=32)
    assert {"mean", "std", "samples", "p10", "p50", "p90"} <= set(result)


def test_forecast_samples_and_expected_value_shapes(small_config) -> None:
    """Forecast samples and deterministic expected values should have valid shapes."""

    gaussian_model, discrete_model, quantizer, x_batch, x_tokens = _forecast_fixture(small_config)
    gaussian = forecast_gaussian(gaussian_model, x_batch.unsqueeze(-1), small_config, n_samples=32)
    discrete = forecast_discrete(discrete_model, x_tokens, quantizer, small_config, n_samples=32)
    expected = forecast_expected_value(discrete_model, x_tokens, quantizer, small_config)
    assert gaussian["samples"].shape == (4, small_config.PRED_LEN, 32)
    assert discrete["samples"].shape == (4, small_config.PRED_LEN, 32)
    assert expected.shape == (4, small_config.PRED_LEN)


def test_ci_ordering(small_config) -> None:
    """Forecast quantiles should be ordered consistently."""

    _, discrete_model, quantizer, _, x_tokens = _forecast_fixture(small_config)
    result = forecast_discrete(discrete_model, x_tokens, quantizer, small_config, n_samples=32)
    assert np.all(result["p10"] <= result["p50"])
    assert np.all(result["p50"] <= result["p90"])


def test_crps_nonnegative(small_config) -> None:
    """CRPS should always be non-negative."""

    # Flatten horizon and batch dimensions into the metric's expected shape.
    _, discrete_model, quantizer, _, x_tokens = _forecast_fixture(small_config)
    result = forecast_discrete(discrete_model, x_tokens, quantizer, small_config, n_samples=32)
    targets = np.zeros(result["samples"].shape[0] * result["samples"].shape[1], dtype=np.float32)
    samples = result["samples"].reshape(-1, result["samples"].shape[-1])
    assert compute_crps(samples, targets) >= 0.0


def test_sampling_vs_expected_differ(small_config) -> None:
    """Sampled discrete forecasts should differ from exact expected-value forecasts."""

    torch.manual_seed(7)
    np.random.seed(7)
    # Seeded sampling makes this stochastic comparison reproducible.
    _, discrete_model, quantizer, _, x_tokens = _forecast_fixture(small_config)
    sampled = forecast_discrete(discrete_model, x_tokens, quantizer, small_config, n_samples=8)
    expected = forecast_expected_value(discrete_model, x_tokens, quantizer, small_config)
    assert np.mean(np.abs(sampled["mean"] - expected)) > 1e-4


def test_decode_restores_continuous(small_config) -> None:
    """Decoded tokens should map back to finite values on the original continuous scale."""

    train_loader, _, _, norm_stats = get_dataloaders(small_config)
    x_batch, _ = next(iter(train_loader))
    x_batch = x_batch[:4]
    x_train, y_train = train_loader.dataset.tensors
    quantizer = Quantizer(num_bins=small_config.NUM_BINS, strategy=small_config.BIN_STRATEGY)
    quantizer.fit(torch.cat([x_train.reshape(-1), y_train.reshape(-1)]).numpy())

    encoded = quantizer.encode_tensor(x_batch)
    decoded = quantizer.decode_tensor(encoded).numpy()
    # Decode back through denormalization to verify original-scale restoration.
    restored = denormalize(decoded, *norm_stats)
    original = denormalize(x_batch.numpy(), *norm_stats)
    max_bin_width = float(np.max(np.diff(quantizer.bin_edges))) * norm_stats[1]

    assert restored.shape == original.shape
    assert np.isfinite(restored).all()
    assert np.max(np.abs(restored - original)) <= max_bin_width + 1e-5
