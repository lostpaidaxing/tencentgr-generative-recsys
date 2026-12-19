#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROLE=phase2
source scripts/colab/runtime.sh
exec "${PYTHON:-python}" scripts/colab/pipeline.py phase2 "$@"
