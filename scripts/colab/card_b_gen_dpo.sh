#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROLE=B
source scripts/colab/runtime.sh
exec "${PYTHON:-python}" scripts/colab/pipeline.py "$ROLE" "$@"
