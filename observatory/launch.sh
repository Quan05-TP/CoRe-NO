#!/usr/bin/env bash
set -euo pipefail
run=${1:?experiment directory}
offset=${2:?0 or 4}
stage=${3:?scale or train}
[[ "$offset" == 0 || "$offset" == 4 ]]
[[ "$stage" == scale || "$stage" == train || "$stage" == infer ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$run/logs"
for g in 0 1 2 3; do
  id=$((g+offset))
  file="$run/logs/$stage.$id"
  (
    flock -n 9 || exit 75
    export CUDA_VISIBLE_DEVICES=$g
    python -Bu -m "observatory.$stage" "$run" "$id" >>"$file.log" 2>&1
  ) 9>"$file.lock" &
  pids[$g]=$!
done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
exit "$code"
