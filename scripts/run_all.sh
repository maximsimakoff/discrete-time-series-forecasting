#!/bin/bash
set -e

# Resolve a Python executable before activating any optional project virtualenv.
if command -v python3 &>/dev/null; then
    PYTHON=python3
elif command -v python &>/dev/null; then
    PYTHON=python
else
    echo "ERROR: no python binary found." >&2
    exit 1
fi

# Prefer local course/project environments so dependency versions stay consistent.
for VENV_PATH in ./venv ../venv ./.venv ../.venv ../nn_env; do
    if [ -f "$VENV_PATH/bin/activate" ]; then
        source "$VENV_PATH/bin/activate"
        PYTHON=python
        SITE_PACKAGES=$(find "$VENV_PATH/lib" -maxdepth 2 \
            -name "site-packages" 2>/dev/null | head -1)
        if [ -n "$SITE_PACKAGES" ]; then
            export PYTHONPATH="$SITE_PACKAGES:$PYTHONPATH"
        fi
        echo "Activated venv at $VENV_PATH"
        break
    fi
done

echo "Using: $($PYTHON --version)"
# Print the selected accelerator for reproducibility in run logs.
DEVICE_STR=$($PYTHON -c "import torch; d='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'; print(d)")
echo "Device: $DEVICE_STR"

# Full pipeline order: train baseline, train discrete models, evaluate, plot, test.
$PYTHON -m training.train_gaussian
$PYTHON -m training.train_discrete
$PYTHON -m evaluation.run_full_evaluation
$PYTHON scripts/generate_report_data.py
pytest tests/ -v

echo "Pipeline complete. Figures in report/figures/"
