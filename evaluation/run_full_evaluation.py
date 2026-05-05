"""CLI wrapper around the full evaluation entry point."""

from __future__ import annotations

import json

from config import Config
from evaluation.forecasting import run_full_evaluation


def main() -> None:
    """Run the full checkpoint evaluation and print the results."""

    # The heavy lifting lives in forecasting.py so CLI and imports share one path.
    cfg = Config()
    results = run_full_evaluation(cfg)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
