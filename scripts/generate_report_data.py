"""Generate figures and summary tables for the project report.

This script is intentionally artifact-oriented: it loads saved metrics
and checkpoints, creates publication figures, and writes report summaries.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    # Allow `python scripts/generate_report_data.py` from the repo root.
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config
from data.dataset import denormalize, get_dataloaders
from evaluation.forecasting import (
    evaluate_discrete_model,
    forecast_discrete,
    forecast_gaussian,
    run_full_evaluation,
)
from models.discrete_lstm import DiscreteLSTM
from models.discrete_rnn import DiscreteRNN
from models.discrete_transformer import DiscreteTransformer
from models.gaussian_rnn import GaussianRNN
from quantization.quantizer import Quantizer
from training.train_discrete import train_discrete


COLORS = {
    # Keep model colors consistent across all report figures.
    "gaussian_rnn": "#1f77b4",
    "discrete_rnn": "#2ca02c",
    "discrete_lstm": "#ff7f0e",
    "discrete_transformer": "#d62728",
}


def _load_gaussian(config: Config) -> tuple[GaussianRNN, dict[str, Any]]:
    """Load the Gaussian model and checkpoint metadata."""

    checkpoint_path = Path(config.CHECKPOINT_DIR) / "gaussian_rnn_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    # Recreate the model class, then hydrate it from the saved state dict.
    model = GaussianRNN(config).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def _load_discrete(model_name: str, config: Config) -> tuple[torch.nn.Module, Quantizer, dict[str, Any]]:
    """Load a discrete model, its quantizer, and checkpoint metadata."""

    checkpoint_path = Path(config.CHECKPOINT_DIR) / f"{model_name}_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    # Registry keeps the checkpoint-loading logic shared across discrete models.
    registry = {
        "discrete_rnn": DiscreteRNN,
        "discrete_lstm": DiscreteLSTM,
        "discrete_transformer": DiscreteTransformer,
    }
    model = registry[model_name](config).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    # Forecast figures must use the same train-only quantizer as evaluation.
    quantizer = Quantizer.load(checkpoint["quantizer_path"])
    return model, quantizer, checkpoint


def _history_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, list[float]]:
    """Extract a training history dictionary from a checkpoint."""

    history = checkpoint.get("history", {})
    # Missing history keys default to empty lists so plotting remains robust.
    return {
        "train_loss": list(history.get("train_loss", [])),
        "val_loss": list(history.get("val_loss", [])),
        "val_mae": list(history.get("val_mae", [])),
        "val_rmse": list(history.get("val_rmse", [])),
    }


def _select_windows(
    test_loader: torch.utils.data.DataLoader,
    count: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a small set of test windows for figure generation."""

    x_batches: list[torch.Tensor] = []
    y_batches: list[torch.Tensor] = []
    collected = 0
    # Use the first chronological test windows so every figure is reproducible.
    for x, y in test_loader:
        for idx in range(x.size(0)):
            x_batches.append(x[idx])
            y_batches.append(y[idx])
            collected += 1
            if collected >= count:
                return torch.stack(x_batches), torch.stack(y_batches)
    raise RuntimeError("Not enough test windows to generate report figures.")


def _coverage_curve(samples: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute empirical versus nominal coverage values."""

    nominal = np.linspace(0.1, 0.9, 9)
    empirical: list[float] = []
    for level in nominal:
        # Central prediction interval for the requested nominal coverage.
        alpha = (1.0 - level) / 2.0
        lower = np.quantile(samples, alpha, axis=-1)
        upper = np.quantile(samples, 1.0 - alpha, axis=-1)
        empirical.append(float(np.mean((targets >= lower) & (targets <= upper))))
    return nominal, np.asarray(empirical, dtype=np.float32)


def _plot_forecast_comparison(
    figure_dir: Path,
    x_plot: np.ndarray,
    y_true: np.ndarray,
    gaussian: dict[str, np.ndarray],
    rnn: dict[str, np.ndarray],
    lstm: dict[str, np.ndarray],
    transformer: dict[str, np.ndarray],
) -> None:
    """Create the multi-window forecast comparison figure."""

    fig, axes = plt.subplots(1, 3, figsize=(18, 4), dpi=150)
    horizon = np.arange(y_true.shape[1])
    for idx, ax in enumerate(axes):
        # Every panel overlays the true trajectory and all four forecast models.
        ax.plot(horizon, y_true[idx], label="Ground truth", color="black", linewidth=2)
        for label, forecast, key in (
            ("Gaussian RNN", gaussian, "gaussian_rnn"),
            ("Discrete RNN", rnn, "discrete_rnn"),
            ("Discrete LSTM", lstm, "discrete_lstm"),
            ("Discrete Transformer", transformer, "discrete_transformer"),
        ):
            ax.plot(horizon, forecast["mean"][idx], label=label, color=COLORS[key])
            ax.fill_between(
                horizon,
                forecast["p10"][idx],
                forecast["p90"][idx],
                color=COLORS[key],
                alpha=0.15,
            )
        ax.set_title(f"Test window {idx + 1}")
        ax.set_xlabel("Forecast step")
        ax.set_ylabel("OT")
    handles, labels = axes[0].get_legend_handles_labels()
    # Five columns fit ground truth plus the four model labels on one line.
    fig.legend(handles, labels, loc="upper center", ncol=5)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    fig.savefig(figure_dir / "forecast_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _plot_uncertainty_comparison(
    figure_dir: Path,
    gaussian_step_samples: np.ndarray,
    discrete_step_samples: np.ndarray,
    gaussian_mean: float,
    gaussian_std: float,
) -> None:
    """Create the uncertainty representation comparison figure."""

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    # Left: parametric Gaussian density; right: empirical histogram of token samples.
    xs = np.linspace(gaussian_mean - 4 * gaussian_std, gaussian_mean + 4 * gaussian_std, 400)
    pdf = (1.0 / (gaussian_std * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((xs - gaussian_mean) / gaussian_std) ** 2)
    axes[0].plot(xs, pdf, color=COLORS["gaussian_rnn"], linewidth=2)
    axes[0].set_title("Gaussian bell curve")
    axes[0].set_xlabel("Forecast value")
    axes[0].set_ylabel("Density")

    axes[1].hist(discrete_step_samples, bins=20, color=COLORS["discrete_lstm"], alpha=0.8)
    axes[1].set_title("Discrete sampled histogram")
    axes[1].set_xlabel("Forecast value")
    axes[1].set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(figure_dir / "uncertainty_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _plot_metrics_bars(figure_dir: Path, results: dict[str, dict[str, float]]) -> None:
    """Create the grouped metric comparison bar chart."""

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    model_names = ["gaussian_rnn", "discrete_rnn", "discrete_lstm", "discrete_transformer"]
    display = {
        "gaussian_rnn": "Gaussian RNN",
        "discrete_rnn": "Discrete RNN",
        "discrete_lstm": "Discrete LSTM",
        "discrete_transformer": "Discrete Transformer",
    }
    metrics = ["mae", "rmse", "crps"]
    x = np.arange(len(model_names))
    width = 0.22
    for idx, metric in enumerate(metrics):
        # Offset the bars so each model has grouped deterministic/probabilistic scores.
        values = [results[name][metric] for name in model_names]
        ax.bar(x + (idx - 1) * width, values, width=width, label=metric.upper())
    ax.set_xticks(x)
    ax.set_xticklabels([display[name] for name in model_names], rotation=10)
    ax.set_ylabel("Score")
    ax.set_title("Forecasting metric comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "metrics_comparison_bar.png", bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(figure_dir: Path, histories: dict[str, dict[str, list[float]]]) -> None:
    """Create the validation loss comparison plot."""

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    display = {
        "gaussian_rnn": "Gaussian RNN",
        "discrete_rnn": "Discrete RNN",
        "discrete_lstm": "Discrete LSTM",
        "discrete_transformer": "Discrete Transformer",
    }
    for name, history in histories.items():
        # Validation loss curves come directly from saved checkpoint histories.
        ax.plot(history["val_loss"], label=display[name], color=COLORS[name])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.set_title("Validation loss across training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "training_curves.png", bbox_inches="tight")
    plt.close(fig)


def _run_bin_size_ablation(
    config: Config,
    test_loader: torch.utils.data.DataLoader,
    norm_stats: tuple[float, float],
) -> list[dict[str, float]]:
    """Train short LSTM runs at multiple bin sizes and collect evaluation metrics."""

    records: list[dict[str, float]] = []
    for bin_size in config.BIN_SIZES:
        # Short runs are used only for the bonus ablation figure, not the main metrics.
        print(f"Running bin-size ablation for {bin_size} bins...")
        ablation_cfg = replace(
            config,
            NUM_BINS=bin_size,
            NUM_EPOCHS=1,
            PATIENCE=min(config.PATIENCE, 1),
            BATCH_SIZE=128,
        )
        full_train_loader, full_val_loader, _, _ = get_dataloaders(ablation_cfg)
        x_train_full, y_train_full = full_train_loader.dataset.tensors
        x_val_full, y_val_full = full_val_loader.dataset.tensors
        train_count = min(512, len(x_train_full))
        val_count = min(128, len(x_val_full))
        x_train = x_train_full[:train_count]
        y_train = y_train_full[:train_count]
        # Limit ablation data so report generation stays lightweight.
        x_val = x_val_full[:val_count]
        y_val = y_val_full[:val_count]
        pin_memory = ablation_cfg.DEVICE in {"cuda", "mps"}
        train_loader = DataLoader(
            TensorDataset(x_train, y_train),
            batch_size=ablation_cfg.BATCH_SIZE,
            shuffle=False,
            pin_memory=pin_memory,
            drop_last=False,
        )
        val_loader = DataLoader(
            TensorDataset(x_val, y_val),
            batch_size=ablation_cfg.BATCH_SIZE,
            shuffle=False,
            pin_memory=pin_memory,
            drop_last=False,
        )
        quantizer = Quantizer(bin_size, strategy=config.BIN_STRATEGY)
        # Fit each ablation quantizer on that run's training subset only.
        quantizer.fit(torch.cat([x_train.reshape(-1), y_train.reshape(-1)]).numpy())
        model = DiscreteLSTM(ablation_cfg)
        train_discrete(
            model,
            f"discrete_lstm_bins_{bin_size}",
            ablation_cfg,
            quantizer,
            train_loader,
            val_loader,
            norm_stats=norm_stats,
        )
        model.eval()
        metrics = evaluate_discrete_model(
            model.to(ablation_cfg.DEVICE),
            test_loader,
            quantizer,
            norm_stats,
            ablation_cfg,
            n_samples=8,
            max_batches=1 if ablation_cfg.DEVICE == "cpu" else None,
        )
        records.append({"num_bins": float(bin_size), "mae": metrics["mae"], "crps": metrics["crps"]})
    return records


def _plot_bin_ablation(figure_dir: Path, records: list[dict[str, float]]) -> None:
    """Create the quantization bin-size ablation plot."""

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    bins = [int(record["num_bins"]) for record in records]
    mae = [record["mae"] for record in records]
    crps = [record["crps"] for record in records]
    ax.plot(bins, mae, marker="o", label="MAE", color=COLORS["discrete_lstm"])
    ax.plot(bins, crps, marker="s", label="CRPS", color=COLORS["gaussian_rnn"])
    ax.set_xlabel("Number of bins")
    ax.set_ylabel("Score")
    ax.set_title("Discrete LSTM bin-size ablation")
    # Start at zero so small absolute differences are not visually exaggerated.
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "bin_size_ablation.png", bbox_inches="tight")
    plt.close(fig)


def _plot_temperature_sampling(
    figure_dir: Path,
    model: torch.nn.Module,
    quantizer: Quantizer,
    x_tokens: torch.LongTensor,
    y_true: np.ndarray,
    config: Config,
    mean: float,
    std: float,
    forecast_samples: int,
) -> None:
    """Create the sampling-temperature sensitivity figure."""

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    horizon = np.arange(y_true.shape[0])
    ax.plot(horizon, y_true, color="black", linewidth=2, label="Ground truth")
    for temperature in config.TEMPERATURES:
        # Temperature affects only inference-time sampling sharpness.
        forecast = forecast_discrete(model, x_tokens, quantizer, config, n_samples=forecast_samples, temperature=temperature)
        mean_forecast = denormalize(forecast["mean"], mean, std)[0]
        p10 = denormalize(forecast["p10"], mean, std)[0]
        p90 = denormalize(forecast["p90"], mean, std)[0]
        ax.plot(horizon, mean_forecast, label=f"T={temperature}")
        ax.fill_between(horizon, p10, p90, alpha=0.12)
    ax.set_xlabel("Forecast step")
    ax.set_ylabel("OT")
    ax.set_title("Temperature controls discrete forecast sharpness")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "temperature_sampling.png", bbox_inches="tight")
    plt.close(fig)


def _plot_reliability(figure_dir: Path, curves: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Create the empirical-versus-nominal coverage reliability plot."""

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", label="Ideal")
    labels = {
        "gaussian_rnn": "Gaussian RNN",
        "discrete_rnn": "Discrete RNN",
        "discrete_lstm": "Discrete LSTM",
        "discrete_transformer": "Discrete Transformer",
    }
    for name, (nominal, empirical) in curves.items():
        # Perfect calibration would lie on the dashed y=x diagonal.
        ax.plot(nominal, empirical, marker="o", color=COLORS[name], label=labels[name])
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Forecast interval reliability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "reliability_plot.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate report figures or perform a dry-run directory check."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    sns.set_theme(style="whitegrid")
    config = Config()
    Config.seed_everything(config.SEED)
    config.ensure_dirs()
    figure_dir = Path(config.FIGURES_DIR)
    figure_dir.mkdir(parents=True, exist_ok=True)
    print("Generating report figures...")

    if args.dry_run:
        print(f"Dry run OK. Figures directory: {figure_dir}")
        return

    summary_path = Path(config.CHECKPOINT_DIR) / "evaluation_summary.json"
    if summary_path.exists():
        # Reuse cached metrics unless the evaluation summary is absent.
        print(f"Using cached evaluation summary: {summary_path}")
        results = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        print("No cached evaluation summary found. Running evaluation...")
        results = run_full_evaluation(config)
    _, _, test_loader, norm_stats = get_dataloaders(config)
    mean, std = norm_stats
    forecast_samples = 200

    print("Loading model checkpoints...")
    # The main report figures compare all four saved model checkpoints.
    gaussian_model, gaussian_ckpt = _load_gaussian(config)
    rnn_model, rnn_quantizer, rnn_ckpt = _load_discrete("discrete_rnn", config)
    lstm_model, lstm_quantizer, lstm_ckpt = _load_discrete("discrete_lstm", config)
    transformer_model, transformer_quantizer, transformer_ckpt = _load_discrete("discrete_transformer", config)

    x_windows, y_windows = _select_windows(test_loader, count=3)
    x_plot = denormalize(x_windows.numpy(), mean, std)
    y_true = denormalize(y_windows.numpy(), mean, std)

    print("Generating forecast comparison figure...")
    gaussian_forecast = forecast_gaussian(gaussian_model, x_windows.unsqueeze(-1), config, n_samples=forecast_samples)
    # Convert normalized model outputs back to the original OT scale for plotting.
    gaussian_forecast = {key: denormalize(value, mean, std) if key != "std" else value * std for key, value in gaussian_forecast.items()}
    gaussian_forecast["std"] = gaussian_forecast["std"].astype(np.float32)
    rnn_tokens = rnn_quantizer.encode_tensor(x_windows.to(config.DEVICE))
    lstm_tokens = lstm_quantizer.encode_tensor(x_windows.to(config.DEVICE))
    transformer_tokens = transformer_quantizer.encode_tensor(x_windows.to(config.DEVICE))
    # Use the same three windows for every discrete model in the comparison.
    rnn_forecast = forecast_discrete(rnn_model, rnn_tokens, rnn_quantizer, config, n_samples=forecast_samples)
    lstm_forecast = forecast_discrete(lstm_model, lstm_tokens, lstm_quantizer, config, n_samples=forecast_samples)
    transformer_forecast = forecast_discrete(
        transformer_model,
        transformer_tokens,
        transformer_quantizer,
        config,
        n_samples=forecast_samples,
    )
    rnn_forecast = {
        # Means/quantiles/samples are normalized values; std is a scale.
        key: (value * std if key == "std" else denormalize(value, mean, std))
        for key, value in rnn_forecast.items()
    }
    lstm_forecast = {
        key: (value * std if key == "std" else denormalize(value, mean, std))
        for key, value in lstm_forecast.items()
    }
    transformer_forecast = {
        key: (value * std if key == "std" else denormalize(value, mean, std))
        for key, value in transformer_forecast.items()
    }

    _plot_forecast_comparison(
        figure_dir,
        x_plot,
        y_true,
        gaussian_forecast,
        rnn_forecast,
        lstm_forecast,
        transformer_forecast,
    )

    diff_scores = np.abs(gaussian_forecast["std"][0] - lstm_forecast["std"][0])
    # Pick the step where Gaussian and discrete uncertainty differ most visibly.
    step_idx = int(np.argmax(diff_scores))
    print("Generating uncertainty comparison figure...")
    _plot_uncertainty_comparison(
        figure_dir,
        gaussian_forecast["samples"][0, step_idx],
        lstm_forecast["samples"][0, step_idx],
        float(gaussian_forecast["mean"][0, step_idx]),
        max(float(gaussian_forecast["std"][0, step_idx]), 1e-6),
    )
    print("Generating metrics and training curve figures...")
    _plot_metrics_bars(figure_dir, results)

    histories = {
        # All histories are loaded from checkpoints, not recomputed.
        "gaussian_rnn": _history_from_checkpoint(gaussian_ckpt),
        "discrete_rnn": _history_from_checkpoint(rnn_ckpt),
        "discrete_lstm": _history_from_checkpoint(lstm_ckpt),
        "discrete_transformer": _history_from_checkpoint(transformer_ckpt),
    }
    _plot_training_curves(figure_dir, histories)

    ablation_records = _run_bin_size_ablation(config, test_loader, norm_stats)
    _plot_bin_ablation(figure_dir, ablation_records)

    print("Generating temperature sampling figure...")
    _plot_temperature_sampling(
        figure_dir,
        lstm_model,
        lstm_quantizer,
        lstm_tokens[:1],
        y_true[0],
        config,
        mean,
        std,
        forecast_samples,
    )

    print("Generating reliability figure...")
    subset_samples = min(16, len(test_loader.dataset))
    # Reliability uses a small fixed subset to keep figure generation fast.
    x_subset = test_loader.dataset.tensors[0][:subset_samples]
    y_subset = denormalize(test_loader.dataset.tensors[1][:subset_samples].numpy(), mean, std)
    gaussian_subset = forecast_gaussian(gaussian_model, x_subset.unsqueeze(-1), config, n_samples=forecast_samples)
    gaussian_subset_samples = denormalize(gaussian_subset["samples"], mean, std)
    rnn_subset = forecast_discrete(
        rnn_model,
        rnn_quantizer.encode_tensor(x_subset.to(config.DEVICE)),
        rnn_quantizer,
        config,
        n_samples=forecast_samples,
    )
    lstm_subset = forecast_discrete(
        lstm_model,
        lstm_quantizer.encode_tensor(x_subset.to(config.DEVICE)),
        lstm_quantizer,
        config,
        n_samples=forecast_samples,
    )
    transformer_subset = forecast_discrete(
        transformer_model,
        transformer_quantizer.encode_tensor(x_subset.to(config.DEVICE)),
        transformer_quantizer,
        config,
        n_samples=forecast_samples,
    )
    curves = {
        "gaussian_rnn": _coverage_curve(gaussian_subset_samples, y_subset),
        "discrete_rnn": _coverage_curve(denormalize(rnn_subset["samples"], mean, std), y_subset),
        "discrete_lstm": _coverage_curve(denormalize(lstm_subset["samples"], mean, std), y_subset),
        "discrete_transformer": _coverage_curve(denormalize(transformer_subset["samples"], mean, std), y_subset),
    }
    _plot_reliability(figure_dir, curves)

    print("Model               MAE     RMSE    CRPS")
    print(f"Gaussian RNN        {results['gaussian_rnn']['mae']:.3f}   {results['gaussian_rnn']['rmse']:.3f}   {results['gaussian_rnn']['crps']:.3f}")
    print(f"Discrete RNN        {results['discrete_rnn']['mae']:.3f}   {results['discrete_rnn']['rmse']:.3f}   {results['discrete_rnn']['crps']:.3f}")
    print(f"Discrete LSTM       {results['discrete_lstm']['mae']:.3f}   {results['discrete_lstm']['rmse']:.3f}   {results['discrete_lstm']['crps']:.3f}")
    print(f"Discrete Transformer {results['discrete_transformer']['mae']:.3f}  {results['discrete_transformer']['rmse']:.3f}   {results['discrete_transformer']['crps']:.3f}")

    summary_path = Path(config.CHECKPOINT_DIR) / "report_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
