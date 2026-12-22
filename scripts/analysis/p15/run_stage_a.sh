#!/usr/bin/env bash
# P15 Stage A end to end: wait until the GPU has enough free memory, extract features, probe, write the summary.
#   bash scripts/analysis/p15/run_stage_a.sh            # waits for >= MIN_FREE_MIB (default 4000) free on GPU 0
#   MIN_FREE_MIB=0 bash scripts/analysis/p15/run_stage_a.sh   # start immediately
set -euo pipefail
cd "$(dirname "$0")/../../.."
export VIMMSD_ENV=server HF_HUB_OFFLINE=1
PY=/home/tltest/.conda/envs/tlenv-sarcasm/bin/python
OUT=data/server/outputs/p15_visobert_probe
MIN_FREE_MIB=${MIN_FREE_MIB:-4000}
mkdir -p "$OUT"
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' ')
  [ "$free" -ge "$MIN_FREE_MIB" ] && break
  echo "$(date -Is) GPU free ${free} MiB < ${MIN_FREE_MIB}, waiting" ; sleep 300
done
echo "$(date -Is) start, GPU free ${free} MiB"
$PY scripts/analysis/p15/extract_features.py --device cuda 2>&1 | tee "$OUT/extract.log"
$PY scripts/analysis/p15/probe.py 2>&1 | tee "$OUT/probe.log"
$PY scripts/analysis/p15/build_summary.py > /dev/null
echo "$(date -Is) done"
