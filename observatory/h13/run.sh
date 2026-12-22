#!/usr/bin/env bash
set -euo pipefail
b=${1:?workspace}
stage=${2:?train or infer}
offset=${3:?slot offset}
task=${4:-all}
[[ "$task" =~ ^(Acoustic|RB|Radiative|all)$ ]]
[[ "$offset" == 0 || "$offset" == 4 ]]
[[ "$stage" == train || "$stage" == infer ]]
test ! -e "$b/labels"
mkdir -p "$b/logs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for gpu in 0 1 2 3; do
  s=$((offset+gpu))
  (
    flock -n 8 || exit 75
    log="$b/logs/$stage.$task.$s.log"
    if ! grep -Fxq "${stage^^} COMPLETE $s $task" "$log" 2>/dev/null; then
      echo "$(date -u +%FT%TZ) start $stage $s"
      args=("$b" "$s")
      if [[ "$task" != all ]]; then args+=("$task"); fi
      CUDA_VISIBLE_DEVICES=$gpu python -Bu -m "observatory.h13.$stage" "${args[@]}" >> "$log" 2>&1
      grep -Fxq "${stage^^} COMPLETE $s $task" "$log"
    fi
    echo "$(date -u +%FT%TZ) finished $stage $s"
  ) 8>"$b/logs/worker.$s.lock" &
  pids[$gpu]=$!
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1; done
exit "$status"
