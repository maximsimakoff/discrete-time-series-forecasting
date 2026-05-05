"""Discrete RNN model.

This is the simplest language-model-style baseline: token embeddings
feed a vanilla RNN, and each time step predicts logits over bins.
"""

from __future__ import annotations

import torch
from torch import nn

from config import Config


class DiscreteRNN(nn.Module):
    """RNN over discrete tokens for next-token probabilistic forecasting."""

    def __init__(self, config: Config) -> None:
        """Construct the discrete RNN model."""

        super().__init__()
        self.num_bins = config.NUM_BINS
        # Continuous scalar values are replaced by learned token embeddings.
        self.embedding = nn.Embedding(config.NUM_BINS, config.EMBED_DIM)
        self.rnn = nn.RNN(
            input_size=config.EMBED_DIM,
            hidden_size=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS,
            batch_first=True,
            dropout=config.DROPOUT if config.NUM_LAYERS > 1 else 0.0,
        )
        # The head returns one categorical distribution over bins per position.
        self.output_head = nn.Linear(config.HIDDEN_DIM, config.NUM_BINS)

    def forward(self, x: torch.LongTensor) -> torch.Tensor:
        """Return token logits for each input position."""

        embedded = self.embedding(x)
        hidden, _ = self.rnn(embedded)
        return self.output_head(hidden)

    def forward_generate(
        self,
        x: torch.LongTensor,
        steps: int,
        temperature: float = 1.0,
    ) -> torch.LongTensor:
        """Sample future tokens autoregressively for the requested number of steps."""

        temperature = max(float(temperature), 1e-6)
        generated: list[torch.Tensor] = []
        current = x
        self.eval()
        with torch.no_grad():
            for _ in range(steps):
                # Condition on all generated tokens so far and sample the next token.
                logits = self.forward(current)[:, -1, :] / temperature
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                generated.append(next_token)
                current = torch.cat([current, next_token], dim=1)
        return torch.cat(generated, dim=1)
