#!/usr/bin/env bash
# One invocation per node, unless stage is pack or seal.
set -euo pipefail
root=${1:?run directory}
stage=${2:?simulate, pack, policy, train, infer, or seal}
offset=${3:-0}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.:${PYTHONPATH-}
mkdir -p "$root/logs"
[[ ! -e "$root/answers" && ! -e "$root/labels" && ! -e "$root/seal.json" ]]
case "$stage" in
  pack) python -Bu -m observatory.h15.simulate "$root" pack; exit ;;
  seal) python -Bu -m observatory.h15.seal "$root"; exit ;;
  simulate|policy|train|infer) ;;
  *) echo "invalid stage" >&2; exit 1 ;;
esac
[[ "$offset" == 0 || "$offset" == 4 ]]
run_one(){
  local slot=$1
  exec 8>"$root/logs/slot$slot.lock"
  flock -n 8
  case "$stage" in
    simulate) python -Bu -m observatory.h15.simulate "$root" "$slot" ;;
    policy) python -Bu -m observatory.h15.acquire "$root" "$slot" both flow wave channel ;;
    train) python -Bu -m observatory.h15.formal "$root" "$slot" main strict ;;
    infer)
      python -Bu -m observatory.h15.predict "$root" "$slot" policy main strict
      python -Bu -m observatory.h15.movie "$root" "$slot"
      python -Bu -m observatory.h15.predict "$root" "$slot" classical
      ;;
  esac
}
pids=()
for g in 0 1 2 3; do
  slot=$((g + offset))
  (export CUDA_VISIBLE_DEVICES="$g"; run_one "$slot") >"$root/logs/${stage}${slot}.$$.log" 2>&1 &
  pids+=("$!")
done
status=0
for id in "${pids[@]}"; do
  wait "$id" || status=1
done
exit "$status"
