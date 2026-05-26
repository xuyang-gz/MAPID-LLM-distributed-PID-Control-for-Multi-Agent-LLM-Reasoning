#!/usr/bin/env bash
set -euo pipefail

# Prints the complete expanded paper matrix by default.
# Set EXECUTE=1 to run; API keys/model endpoint env vars must be provided by the user.
EXEC_FLAG=""
if [[ "${EXECUTE:-0}" == "1" ]]; then
  EXEC_FLAG="--execute"
fi

python scripts/check_paper_coverage.py
python scripts/run_paper_matrix.py ${EXEC_FLAG}
