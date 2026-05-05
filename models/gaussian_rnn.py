"""Gaussian RNN baseline.

This model preserves the original continuous-output forecasting setup:
the RNN predicts a Gaussian mean and scale for the full horizon.
"""

from __future__ import annotations

import torch
from torch import nn

from config import Config


class GaussianRNN(nn.Module):
    """Autoregressive-style RNN baseline with Gaussian outputs."""

    def __init__(self, config: Config) -> None:
        """Construct the Gaussian RNN baseline."""

        super().__init__()
        self.pred_len = config.PRED_LEN
        # Scalar OT values are fed directly, unlike the embedded discrete models.
        self.rnn = nn.RNN(
            input_size=1,
            hidden_size=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS,
            batch_first=True,
            dropout=config.DROPOUT if config.NUM_LAYERS > 1 else 0.0,
        )
        # Predict both mu and log_sigma for each horizon step.
        self.head = nn.Linear(config.HIDDEN_DIM, config.PRED_LEN * 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the Gaussian mean and log standard deviation forecasts."""

        output, _ = self.rnn(x)
        # The final context state summarizes the observed window for direct forecasting.
        last_hidden = output[:, -1, :]
        stats = self.head(last_hidden)
        mu, log_sigma = torch.chunk(stats, 2, dim=-1)
        # Clamp scale logits to keep Gaussian NLL numerically stable.
        return mu, torch.clamp(log_sigma, min=-6.0, max=4.0)

    @staticmethod
    def gaussian_nll(mu: torch.Tensor, log_sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute the mean Gaussian negative log-likelihood."""

        # Constants are omitted because they do not affect training comparisons here.
        sigma_sq = torch.exp(2.0 * log_sigma)
        loss = log_sigma + 0.5 * ((y - mu) ** 2) / sigma_sq
        return loss.mean()
