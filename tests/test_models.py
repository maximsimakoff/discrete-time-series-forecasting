"""Tests for model forward passes and causal behavior.

These tests verify the architectural contracts used by training and
evaluation: tensor shapes, token generation ranges, causal masking,
temperature behavior, and Gaussian NLL stability.
"""

from __future__ import annotations

import numpy as np
import torch

from config import Config
from models.discrete_lstm import DiscreteLSTM
from models.discrete_rnn import DiscreteRNN
from models.discrete_transformer import DiscreteTransformer
from models.gaussian_rnn import GaussianRNN


def test_gaussian_rnn_output_shapes(small_config: Config) -> None:
    """Gaussian RNN should emit mean and log-sigma tensors with forecast length."""

    model = GaussianRNN(small_config)
    x = torch.randn(4, small_config.SEQ_LEN, 1)
    mu, log_sigma = model(x)
    assert mu.shape == torch.Size([4, small_config.PRED_LEN])
    assert log_sigma.shape == torch.Size([4, small_config.PRED_LEN])


def test_discrete_models_output_and_generation(small_config: Config) -> None:
    """Discrete models should emit logits and valid generated token ranges."""

    # All discrete architectures expose the same forward and generation API.
    x_tokens = torch.randint(0, small_config.NUM_BINS, (4, small_config.SEQ_LEN))
    for model_cls in (DiscreteRNN, DiscreteLSTM, DiscreteTransformer):
        model = model_cls(small_config)
        logits = model(x_tokens)
        generated = model.forward_generate(x_tokens, steps=small_config.PRED_LEN)
        assert logits.shape == torch.Size([4, small_config.SEQ_LEN, small_config.NUM_BINS])
        assert generated.shape == torch.Size([4, small_config.PRED_LEN])
        assert generated.min() >= 0
        assert generated.max() < small_config.NUM_BINS


def test_causal_mask(small_config: Config) -> None:
    """Transformer outputs before a cutoff should not depend on later tokens."""

    model = DiscreteTransformer(small_config)
    model.eval()
    x = torch.randint(0, small_config.NUM_BINS, (1, small_config.SEQ_LEN))
    logits_orig = model(x).detach().clone()
    x_modified = x.clone()
    # If the mask is causal, changing future tokens cannot affect earlier logits.
    x_modified[0, 6:] = 0
    logits_mod = model(x_modified).detach()
    diff = torch.abs(logits_orig[0, :6] - logits_mod[0, :6]).max().item()
    assert diff < 1e-4


def test_temperature_effect(small_config: Config) -> None:
    """Lower temperature should produce a lower-entropy next-token distribution."""

    # Temperature is tested directly on logits so sampling randomness is irrelevant.
    model = DiscreteLSTM(small_config)
    x = torch.randint(0, small_config.NUM_BINS, (1, small_config.SEQ_LEN))
    logits = model(x)[:, -1, :]
    low = torch.softmax(logits / 0.5, dim=-1)
    high = torch.softmax(logits / 2.0, dim=-1)
    low_entropy = -torch.sum(low * torch.log(low + 1e-8)).item()
    high_entropy = -torch.sum(high * torch.log(high + 1e-8)).item()
    assert low_entropy < high_entropy


def test_gaussian_rnn_nll_loss(small_config: Config) -> None:
    """Gaussian NLL should return a finite scalar loss."""

    model = GaussianRNN(small_config)
    x = torch.randn(4, small_config.SEQ_LEN, 1)
    y = torch.randn(4, small_config.PRED_LEN)
    mu, log_sigma = model(x)
    loss = GaussianRNN.gaussian_nll(mu, log_sigma, y)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
