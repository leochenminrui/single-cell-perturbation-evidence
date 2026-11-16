#!/usr/bin/env bash
# Check and reproduce the distributed tables and figures.
set -euo pipefail
cd "$(dirname "$0")"
task_python="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-check}" in
  check)
    "$task_python" verify_archive.py
    "$task_python" review/scripts/verify_compact_results.py --root .
    "$task_python" review/scripts/test_strict_claim_filter_20261009.py
    ;;
  files)
    "$task_python" verify_archive.py
    ;;
  tables)
    "$task_python" review/scripts/build_synthesis_decision_20261009.py
    ;;
  figures)
    mkdir -p review/outputs
    "$task_python" review/scripts/render_unified_figures.py
    ;;
  *)
    echo 'Usage: bash reproduce.sh [check|files|tables|figures]' >&2
    exit 2
    ;;
esac
