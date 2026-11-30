#!/usr/bin/env bash
# Live demo driver. Usage: ./demo.sh [1|2|3|4]
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
export ABOPT_DEVICE=cpu

case "${1:-}" in
  1) echo "== Scaffold annotation + developability scan ==" ; abopt scan ;;
  2) echo "== Campaign: affinity-gated shortlist ==" ; abopt design --run-dir runs/live_affinity ;;
  3) echo "== Campaign: Pareto front across affinity AND liability ==" ; abopt design --max-pred-ddg 0.6 --shortlist 14 --run-dir runs/live_pareto ;;
  4) echo "== Validation report (pre-computed; `abopt validate` regenerates it) =="
     if [ -f docs/VALIDATION.txt ]; then cat docs/VALIDATION.txt; else cat docs/VALIDATION.md; fi ;;
  t) echo "== Test suite ==" ; pytest -q ;;
  *) echo "usage: ./demo.sh [1=scan 2=design 3=pareto 4=validation t=tests]" ; exit 1 ;;
esac
