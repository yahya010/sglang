#!/bin/bash
# tie_job.sh GPU PORT MODEL OUT.json SERVER_ARGS -- SMOKE.json...
# Launch a no-spec server of MODEL, teacher-force every smoke JSON through it (tie_check.py).
source /data/ml4/hidraft/env.sh
G=$1; P=$2; M=$3; O=$4; shift 4
SA=(); while [ "$1" != "--" ]; do SA+=("$1"); shift; done; shift
D=$(dirname "$0")
CUDA_VISIBLE_DEVICES=$G HF_HUB_OFFLINE=1 $H/venv-sgl/bin/python -m sglang.launch_server --model-path $M \
  --port $P --host 127.0.0.1 "${SA[@]}" > ${O%.json}.server.log 2>&1 &
SP=$!
until curl -sf http://127.0.0.1:$P/health_generate >/dev/null; do kill -0 $SP 2>/dev/null || exit 1; sleep 3; done
HF_HUB_OFFLINE=1 $H/venv-sgl/bin/python $D/tie_check.py --port $P --model $M "$@" > $O; rc=$?
kill $SP; wait $SP 2>/dev/null; exit $rc
