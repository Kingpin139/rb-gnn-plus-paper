#!/usr/bin/env bash
set -euo pipefail
PY="${PYTHON:-python3}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "$DIR/paysim_scorecard.json" ]; then
  echo "=== [$(date +%H:%M:%S)] Starting PaySim ==="
  "$PY" "$DIR/run_paysim.py" > "$DIR/paysim.log" 2>&1
  echo "=== [$(date +%H:%M:%S)] PaySim DONE ==="
fi

if [ ! -f "$DIR/ibm_aml_scorecard.json" ]; then
  echo "=== [$(date +%H:%M:%S)] Starting IBM AML ==="
  "$PY" "$DIR/run_ibm_aml.py" > "$DIR/ibm_aml.log" 2>&1
  echo "=== [$(date +%H:%M:%S)] IBM AML DONE ==="
fi

if [ ! -f "$DIR/ieee_cis_scorecard.json" ]; then
  echo "=== [$(date +%H:%M:%S)] Starting IEEE-CIS ==="
  "$PY" "$DIR/run_ieee_cis.py" > "$DIR/ieee_cis.log" 2>&1
  echo "=== [$(date +%H:%M:%S)] IEEE-CIS DONE ==="
fi

echo "=== [$(date +%H:%M:%S)] ALL REMAINING DATASETS COMPLETE ==="
