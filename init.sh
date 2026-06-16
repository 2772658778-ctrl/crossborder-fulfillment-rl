#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== CrossBorder-Fulfillment-RL Startup ==="
echo "Working directory: $(pwd)"

# Run unified verification
python scripts/verify_repo.py
EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "=== Startup OK ==="
else
    echo ""
    echo "=== Startup FAILED (exit code $EXIT_CODE) ==="
    echo "Fix verification errors before proceeding."
fi

exit $EXIT_CODE
