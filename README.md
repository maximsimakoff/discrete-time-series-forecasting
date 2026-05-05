# Discrete Time Series Forecasting

Neural Networks Project 3: discrete probabilistic forecasting on the ETTh1
Oil Temperature series.

This project reframes time series forecasting as next-token prediction. The
continuous target signal is normalized, quantized into bins, and modeled as a
categorical token sequence, similar to a language model. Discrete sequence
models are compared against a Gaussian RNN baseline on point forecast accuracy
and probabilistic calibration.

## Reports and figures

- [Final report PDF](report/Project3_Report_Final.pdf)
- [Final report Markdown](report/Project3_Report_Final.md)
- [Detailed project report](report/Project3_Report.md)
- [Generated report figures](report/figures/)

## Results

| Model | MAE | RMSE | CRPS | NLL |
|---|---:|---:|---:|---:|
| GaussianRNN | 2.697 | 3.270 | 1.887 | 1.717 |
| DiscreteRNN | **2.017** | **2.685** | 1.349 | 2.041 |
| DiscreteLSTM | 3.682 | 5.285 | 2.956 | 2.837 |
| DiscreteTransformer | 2.212 | 3.058 | **1.282** | 2.002 |

The best discrete point forecaster is `DiscreteRNN`, improving MAE by 25.2%
over the Gaussian baseline. The best probabilistic forecaster is
`DiscreteTransformer`, improving CRPS by 32.1%.

## Forecast comparison

![Forecast comparison](report/figures/forecast_comparison.png)

## Uncertainty and calibration

![Uncertainty comparison](report/figures/uncertainty_comparison.png)

![Reliability plot](report/figures/reliability_plot.png)

## Metrics and training behavior

![Metrics comparison](report/figures/metrics_comparison_bar.png)

![Training curves](report/figures/training_curves.png)

## Ablations

![Bin size ablation](report/figures/bin_size_ablation.png)

![Temperature sampling](report/figures/temperature_sampling.png)

## Method

The dataset is split chronologically into 70% train, 10% validation, and 20%
test. Each example uses a 96-step context window to forecast the next 24 steps.
The default discrete setup fits 128 uniform bins on the training split only to
avoid leakage.

Implemented models:

| Model | Description |
|---|---|
| `GaussianRNN` | Continuous baseline trained with Gaussian negative log-likelihood. |
| `DiscreteRNN` | Tokenized input, recurrent hidden state, cross-entropy loss. |
| `DiscreteLSTM` | LSTM variant of the discrete recurrent model. |
| `DiscreteTransformer` | Causal Transformer encoder for next-token forecasting. |

Discrete models generate forecasts autoregressively by sampling one token at a
time. Multiple sampled trajectories are decoded through bin centers to estimate
point forecasts, uncertainty intervals, and CRPS.

## Repository layout

```text
data/                  ETTh1 dataset loader and source CSV
models/                Gaussian and discrete forecasting models
quantization/          Uniform and quantile binning utilities
training/              Training loops for baseline and discrete models
evaluation/            Forecast generation and metric computation
scripts/               End-to-end run and report data generation scripts
tests/                 Unit tests for data, models, training, and metrics
report/                Final reports and publication-ready PNG figures
checkpoints/           Generated metric summaries and local training artifacts
notebooks/             Exploration and reference notebooks
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Run the full training, evaluation, plotting, and test pipeline:

```bash
bash scripts/run_all.sh
```

Run only the tests:

```bash
pytest tests/ -v
```

Expected full runtime on Apple Silicon MPS is roughly 40 minutes.

## Generated artifacts

The tracked report artifacts are intentionally kept in `report/` so the GitHub
README renders the final analysis without rerunning training. Model weights,
quantizers, Python caches, local environments, and other reproducible runtime
outputs are ignored by `.gitignore`.
