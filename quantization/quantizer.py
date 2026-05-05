"""Discrete quantization utilities.

The quantizer is the bridge between continuous ETTh1 values and the
token indices consumed by the discrete sequence models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Self

import numpy as np
import torch


class Quantizer:
    """Fit continuous values into discrete bins and decode them back."""

    def __init__(self, num_bins: int, strategy: str = "uniform") -> None:
        """Initialize a quantizer with the requested number of bins and strategy."""

        # Keep the strategy explicit so saved NPZ files are self-describing.
        if strategy not in {"uniform", "quantile"}:
            raise ValueError("strategy must be 'uniform' or 'quantile'.")
        self.num_bins = int(num_bins)
        self.strategy = strategy
        self.bin_edges: np.ndarray | None = None
        self.bin_centers: np.ndarray | None = None

    def fit(self, data: np.ndarray) -> Self:
        """Fit bin edges and centers using training data only."""

        values = np.asarray(data, dtype=np.float32).reshape(-1)
        vmin = float(values.min())
        vmax = float(values.max())
        if np.isclose(vmin, vmax):
            # Degenerate inputs still need a nonzero interval for bin centers.
            vmax = vmin + 1e-6

        if self.strategy == "uniform":
            # Main assignment path: equal-width bins over the training range.
            edges = np.linspace(vmin, vmax, self.num_bins + 1, dtype=np.float32)
        else:
            # Bonus path: empirical quantiles give denser resolution in common regions.
            quantiles = np.linspace(0.0, 1.0, self.num_bins + 1)
            edges = np.quantile(values, quantiles).astype(np.float32)
            edges[0] = min(edges[0], vmin)
            edges[-1] = max(edges[-1], vmax)

        self.bin_edges = edges
        self.bin_centers = ((edges[:-1] + edges[1:]) / 2.0).astype(np.float32)
        return self

    def encode(self, values: np.ndarray) -> np.ndarray:
        """Map values into integer bin indices."""

        if self.bin_edges is None:
            raise RuntimeError("Quantizer must be fit before encoding.")
        # np.digitize returns the insertion bucket; clipping handles out-of-range val/test values.
        encoded = np.digitize(
            np.asarray(values, dtype=np.float32),
            self.bin_edges[1:-1],
            right=False,
        )
        return np.clip(encoded, 0, self.num_bins - 1).astype(np.int64)

    def decode(self, indices: np.ndarray) -> np.ndarray:
        """Map integer bin indices back to bin-center values."""

        if self.bin_centers is None:
            raise RuntimeError("Quantizer must be fit before decoding.")
        clipped = np.clip(np.asarray(indices, dtype=np.int64), 0, self.num_bins - 1)
        return self.bin_centers[clipped].astype(np.float32)

    def encode_tensor(self, t: torch.Tensor) -> torch.LongTensor:
        """Encode a tensor of values into discrete bin indices."""

        if self.bin_edges is None:
            raise RuntimeError("Quantizer must be fit before encoding.")
        # Keep tensor encoding on the caller's device to avoid CPU/GPU transfers in training.
        edges = torch.tensor(self.bin_edges[1:-1], device=t.device, dtype=t.dtype)
        encoded = torch.bucketize(t, edges, right=False)
        return encoded.clamp(0, self.num_bins - 1).long()

    def decode_tensor(self, t: torch.LongTensor) -> torch.FloatTensor:
        """Decode a tensor of bin indices into bin-center values."""

        if self.bin_centers is None:
            raise RuntimeError("Quantizer must be fit before decoding.")
        # Decoding uses bin centers so sampled tokens become continuous forecast values.
        centers = torch.tensor(self.bin_centers, device=t.device, dtype=torch.float32)
        clipped = t.clamp(0, self.num_bins - 1)
        return centers[clipped]

    def get_bin_centers(self) -> np.ndarray:
        """Return the fitted bin centers."""

        if self.bin_centers is None:
            raise RuntimeError("Quantizer must be fit before requesting centers.")
        return self.bin_centers.copy()

    def save(self, path: str | Path) -> Path:
        """Persist the fitted quantizer to an NPZ file."""

        if self.bin_edges is None or self.bin_centers is None:
            raise RuntimeError("Quantizer must be fit before saving.")
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Store all metadata needed to recreate the exact tokenization at evaluation time.
        np.savez(
            output_path,
            num_bins=self.num_bins,
            strategy=self.strategy,
            bin_edges=self.bin_edges,
            bin_centers=self.bin_centers,
        )
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "Quantizer":
        """Load a quantizer from an NPZ file."""

        data = np.load(Path(path), allow_pickle=True)
        # Loading is a classmethod so callers receive a fully fit Quantizer instance.
        quantizer = cls(int(data["num_bins"]), str(data["strategy"]))
        quantizer.bin_edges = data["bin_edges"].astype(np.float32)
        quantizer.bin_centers = data["bin_centers"].astype(np.float32)
        return quantizer
