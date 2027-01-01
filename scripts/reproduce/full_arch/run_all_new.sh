#!/usr/bin/env bash
set -euo pipefail
PY="${PYTHON:-python3}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TORCH_NUM_THREADS=8
export OMP_NUM_THREADS=8

echo "[$(date '+%H:%M:%S')] Starting RG-83 full architecture runs..."

if [ ! -f "$DIR/elliptic_full_results.json" ]; then
  echo "[$(date '+%H:%M:%S')] === Running Elliptic++ ==="
  "$PY" "$DIR/run_elliptic_full.py" > "$DIR/elliptic.log" 2>&1
  echo "[$(date '+%H:%M:%S')] === Elliptic++ DONE ==="
fi

if [ ! -f "$DIR/paysim_full_results.json" ]; then
  echo "[$(date '+%H:%M:%S')] === Running PaySim ==="
  "$PY" "$DIR/run_paysim_full.py" > "$DIR/paysim.log" 2>&1
  echo "[$(date '+%H:%M:%S')] === PaySim DONE ==="
fi

if [ ! -f "$DIR/ibm_aml_full_results.json" ]; then
  echo "[$(date '+%H:%M:%S')] === Running IBM AML ==="
  "$PY" "$DIR/run_ibm_aml_full.py" > "$DIR/ibm_aml.log" 2>&1
  echo "[$(date '+%H:%M:%S')] === IBM AML DONE ==="
fi

echo "[$(date '+%H:%M:%S')] ALL RG-83 RUNS COMPLETE!"
