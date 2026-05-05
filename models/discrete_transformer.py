"""Discrete transformer model.

This model applies a causal Transformer encoder to quantized time-series
tokens, matching the next-token prediction framing used in language models.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from config import Config


class SinusoidalPositionalEncoding(nn.Module):
    """Add deterministic sinusoidal positional information to token embeddings."""

    def __init__(self, embed_dim: int, max_seq_len: int) -> None:
        """Precompute sinusoidal encodings up to the maximum sequence length."""

        super().__init__()
        # Fixed sinusoidal encodings avoid adding extra learned position parameters.
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / embed_dim)
        )
        pe = torch.zeros(max_seq_len, embed_dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encodings to an embedded token sequence."""

        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class DiscreteTransformer(nn.Module):
    """Causal transformer encoder for next-token probabilistic forecasting."""

    def __init__(self, config: Config) -> None:
        """Construct the discrete transformer model."""

        super().__init__()
        self.num_bins = config.NUM_BINS
        self.max_seq_len = config.MAX_SEQ_LEN
        # Embedding and position encoding convert token IDs into a sequence representation.
        self.embedding = nn.Embedding(config.NUM_BINS, config.EMBED_DIM)
        self.positional_encoding = SinusoidalPositionalEncoding(config.EMBED_DIM, config.MAX_SEQ_LEN)
        # TransformerEncoder is used with an explicit causal mask in forward().
        layer = nn.TransformerEncoderLayer(
            d_model=config.EMBED_DIM,
            nhead=config.NHEAD,
            dim_feedforward=config.DIM_FEEDFORWARD,
            dropout=config.DROPOUT,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=config.NUM_LAYERS)
        self.output_head = nn.Linear(config.EMBED_DIM, config.NUM_BINS)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create an upper-triangular causal attention mask."""

        # -inf above the diagonal prevents attention to future time steps.
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
        return torch.triu(mask, diagonal=1)

    def forward(self, x: torch.LongTensor) -> torch.Tensor:
        """Return causal token logits for each input position."""

        if x.size(1) > self.max_seq_len:
            raise ValueError(f"Sequence length {x.size(1)} exceeds MAX_SEQ_LEN={self.max_seq_len}.")
        embedded = self.embedding(x)
        encoded = self.positional_encoding(embedded)
        mask = self._causal_mask(x.size(1), x.device)
        # Each position can attend only to itself and earlier positions.
        hidden = self.transformer(encoded, mask=mask)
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
                # Limit context to MAX_SEQ_LEN so long rollouts stay within positional capacity.
                window = current[:, -self.max_seq_len :]
                logits = self.forward(window)[:, -1, :] / temperature
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                generated.append(next_token)
                current = torch.cat([current, next_token], dim=1)
        return torch.cat(generated, dim=1)
