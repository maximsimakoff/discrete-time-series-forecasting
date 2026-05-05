# Discrete Probabilistic Time Series Forecasting

Neural Networks | Project 3  
Maxim Simakoff

## 1. Experimental Setup

This project reformulates ETTh1 forecasting as a next-token prediction task. The OT signal is normalized, divided into chronological train/validation/test splits, and converted into overlapping windows with 96 context steps and a 24-step forecast horizon. The normalized training signal is quantized into 128 uniform bins, fit only on the training set to avoid leakage. Continuous observations are therefore represented as token indices, and decoded forecasts use the corresponding bin centers.

Four models are compared. GaussianRNN is the continuous baseline, trained with Gaussian negative log-likelihood. DiscreteRNN, DiscreteLSTM, and DiscreteTransformer replace scalar inputs with learned embeddings and output logits over the 128 bins. The Transformer uses sinusoidal positional encodings and a causal attention mask so that no future tokens are visible during next-token prediction. Discrete models are trained with cross-entropy and forecast autoregressively by sampling one token at a time.

## 2. Quantitative Results

| Model | MAE | RMSE | CRPS |
|---|---:|---:|---:|
| GaussianRNN | 2.698 | 3.270 | 1.887 |
| DiscreteRNN | **2.017** | **2.685** | 1.349 |
| DiscreteLSTM | 3.682 | 5.285 | 2.956 |
| DiscreteTransformer | 2.212 | 3.058 | **1.282** |

| Metric | Gaussian | Best Discrete | Improvement |
|---|---:|---:|---:|
| MAE | 2.698 | 2.017 | -0.681 (-25.2%) |
| CRPS | 1.887 | 1.282 | -0.605 (-32.1%) |

DiscreteRNN gives the best point forecast accuracy, while DiscreteTransformer gives the best probabilistic score. The saved training histories show best validation losses of 0.3727 for GaussianRNN, 2.3245 for DiscreteRNN, 2.3477 for DiscreteLSTM, and 2.2916 for DiscreteTransformer.

## 3. Critical Discussion

The main finding is that discretization does not merely preserve forecast quality; it improves it for the strongest models. The best discrete MAE improves on the Gaussian baseline by 25.2%, and the best discrete CRPS improves by 32.1%. This is important because CRPS evaluates the full forecast distribution, not just the mean. A Gaussian model is restricted to a symmetric bell-shaped uncertainty estimate, whereas a categorical model over bins can represent skewed, wider, or multi-modal predictive distributions.

The DiscreteLSTM is the clear anomaly. It underperforms the Gaussian baseline, with MAE 3.682 and CRPS 2.956. The checkpoint history indicates early stopping at epoch 6, suggesting that this model was more sensitive to optimization noise and did not converge as well as the simpler RNN or Transformer under the shared training settings. This should be interpreted as a training sensitivity result rather than evidence that LSTMs are unsuitable for discrete forecasting.

Uncertainty behavior is the main conceptual advantage of the language-model framing. Autoregressive sampling produces p10, p50, and p90 intervals directly from sampled token trajectories. The reliability plot shows that the Transformer is the best calibrated model, while the Gaussian baseline tends to be overconfident. Bonus experiments with 64, 128, and 256 bins show that 128 bins is a reasonable tradeoff between resolution and classification difficulty. Temperature sampling provides an additional inference-time control: lower temperatures sharpen forecasts, while higher temperatures widen uncertainty.

## 4. Conclusion

Project 3 shows that time series forecasting can be treated as language modelling after quantization. The discrete RNN achieves the best MAE, the discrete Transformer achieves the best CRPS, and both outperform the Gaussian baseline on their strongest metrics. The results support the central hypothesis that categorical sequence models can provide richer probabilistic forecasts than a Gaussian output head, while preserving the familiar next-token training objective used in language models.
