#!/bin/bash
# Re-run every Phase 2 parity comparison from the saved smoke JSONs.
cd "$(dirname "$0")"
P=${PY:-/data/ml4/hidraft/venv-sgl/bin/python}
pairs=(
  "27b_mtp_native 27b_mtp_hidraft"
  "27b_dflash2_native 27b_dflash2_hidraft"
  "27b_dspark_native 27b_dspark_native_r2"
  "27b_dspark_fa4_native 27b_dspark_fa4_native_r2"
  "27b_dspark_fa4_native 27b_dspark_fa4_hidraft"
  "27b_dspark_det_native 27b_dspark_det_hidraft"
  "27b_nospec 27b_mtp_native"
  "fn_mtp_native fn_mtp_native_r2"
  "fn_mtp_native fn_mtp_hidraft"
  "fn_nospec fn_mtp_native"
  "fn_det_mtp_native fn_det_mtp_native_r2"
  "fn_det_mtp_native fn_det_mtp_hidraft"
  "fn_det_mtp_native fn_det_mtp_native_ndt3"
  "fn_det_mtp_native fn_det_mtp_native_ndt2"
  "fn_det_nospec fn_det_mtp_native"
  "fn_dflash2q4_native fn_dflash2q4_hidraft"
)
for p in "${pairs[@]}"; do
  set -- $p
  echo "### $1 vs $2"; echo '```'
  $P parity.py results/smoke_$1.json results/smoke_$2.json
  echo '```'
done
