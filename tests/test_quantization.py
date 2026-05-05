"""Tests for the quantizer implementation.

The quantizer is central to the discrete forecasting assignment, so these
tests cover both uniform main-task bins and quantile bonus bins.
"""

from __future__ import annotations

import numpy as np
import torch

from quantization.quantizer import Quantizer


def test_fit_uniform() -> None:
    """Uniform quantization should span the observed min and max."""

    data = np.linspace(-2.0, 3.0, 100, dtype=np.float32)
    quantizer = Quantizer(num_bins=16, strategy="uniform").fit(data)
    assert len(quantizer.bin_edges) == 17
    assert np.isclose(quantizer.bin_edges[0], data.min())
    assert np.isclose(quantizer.bin_edges[-1], data.max())


def test_fit_quantile() -> None:
    """Quantile quantization should follow empirical quantiles."""

    data = np.random.default_rng(7).normal(size=200).astype(np.float32)
    quantizer = Quantizer(num_bins=8, strategy="quantile").fit(data)
    expected = np.quantile(data, np.linspace(0.0, 1.0, 9)).astype(np.float32)
    assert np.allclose(quantizer.bin_edges, expected, atol=1e-5)


def test_encode_range() -> None:
    """Encoded values should stay within valid bin indices."""

    data = np.random.default_rng(3).normal(size=300).astype(np.float32)
    quantizer = Quantizer(num_bins=32, strategy="uniform").fit(data)
    encoded = quantizer.encode(data)
    assert encoded.min() >= 0
    assert encoded.max() <= 31


def test_decode_invertible() -> None:
    """Encode-decode roundtrip error should stay within one bin width."""

    data = np.random.default_rng(11).normal(size=256).astype(np.float32)
    quantizer = Quantizer(num_bins=32, strategy="uniform").fit(data)
    encoded = quantizer.encode(data)
    decoded = quantizer.decode(encoded)
    bin_width = (data.max() - data.min()) / 32
    assert np.max(np.abs(decoded - data)) <= bin_width + 1e-5


def test_no_training_leakage() -> None:
    """Fitting on train data should allow val and test encoding without refitting."""

    # Encoding held-out values must not mutate train-fitted bin edges.
    data = np.arange(120, dtype=np.float32)
    train, val, test = data[:70], data[70:95], data[95:]
    quantizer = Quantizer(num_bins=10, strategy="uniform").fit(train)
    edges_before = quantizer.bin_edges.copy()
    _ = quantizer.encode(val)
    _ = quantizer.encode(test)
    assert np.array_equal(edges_before, quantizer.bin_edges)


def test_save_load(tmp_path) -> None:
    """Saving and loading should preserve fitted bin edges."""

    # Checkpoint evaluation relies on this exact serialization roundtrip.
    data = np.random.default_rng(19).normal(size=200).astype(np.float32)
    quantizer = Quantizer(num_bins=20, strategy="uniform").fit(data)
    output = tmp_path / "quantizer.npz"
    quantizer.save(output)
    loaded = Quantizer.load(output)
    assert np.array_equal(quantizer.bin_edges, loaded.bin_edges)


def test_encode_tensor() -> None:
    """Tensor encoding should return a long tensor of matching shape."""

    data = np.random.default_rng(23).normal(size=200).astype(np.float32)
    quantizer = Quantizer(num_bins=12, strategy="uniform").fit(data)
    encoded = quantizer.encode_tensor(torch.from_numpy(data[:16]))
    assert encoded.dtype == torch.long
    assert encoded.shape == torch.Size([16])


def test_quantile_vs_uniform_differ() -> None:
    """Uniform and quantile strategies should produce different edges on skewed data."""

    data = np.random.default_rng(29).lognormal(mean=0.0, sigma=1.0, size=512).astype(np.float32)
    uniform = Quantizer(num_bins=16, strategy="uniform").fit(data)
    quantile = Quantizer(num_bins=16, strategy="quantile").fit(data)
    assert not np.allclose(uniform.bin_edges, quantile.bin_edges)
