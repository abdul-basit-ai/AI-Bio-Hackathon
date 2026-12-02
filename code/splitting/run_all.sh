#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="$ROOT/.venv/bin/python"
OUT_ARGS=()
if [[ $# -ge 1 ]]; then OUT_ARGS=(--out "$1"); fi
FORCE=()
if [[ "${A51_FORCE_RESPLIT:-0}" == "1" ]]; then FORCE=(--force); fi
cd "$HERE"
"$PY" make_splits.py "${OUT_ARGS[@]}" "${FORCE[@]}"
"$PY" audit.py "${OUT_ARGS[@]}" > /dev/null
"$PY" validate.py "${OUT_ARGS[@]}" | tail -1
"$PY" stats.py "${OUT_ARGS[@]}" > /dev/null
"$PY" figures.py "${OUT_ARGS[@]}"
OD="${1:-$ROOT/Splitdata}/v1"
cp "$HERE/B_parameter_scan.csv" "$OD/stats/B_parameter_scan.csv"
