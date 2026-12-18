#!/usr/bin/env bash
# From the checkout root. Use a fresh output, shared across both hosts.
set -euo pipefail
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
raw=$1
public=$2
root=$3
rank=${4:-0}
nodes=${5:-1}
cards=${6:-1}
mkdir -p "$root"
((rank>=0 && rank<nodes && cards>0 && cards*nodes<=8))
wait_for() {
  for ((attempt=0;attempt<1800;attempt++)); do
    if [[ -f "$1" ]]; then return 0; fi
    sleep 2
  done
  echo "Missing $1" >&2
  exit 1
}
if ((rank==0)) && [[ ! -f "$root/ready" ]]; then
  python -B -m evolve.panel "$raw" "$public"
  touch "$root/ready"
fi
wait_for "$root/ready"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
(( ${#devices[@]} >= cards ))
pids=()
for ((i=0;i<cards;i++)); do
  s=$((rank*cards+i))
  CUDA_VISIBLE_DEVICES="${devices[i]}" python -Bu -m evolve.run "$public" "$root" \
    --slot "$s" --slots "$((nodes*cards))" > "$root/slot-$s.log" 2>&1 &
  pids+=("$!")
done
if ((rank==0)); then
  python -Bu -m evolve.assess analytic "$public" "$root"
fi
for p in "${pids[@]}"; do wait "$p"; done
touch "$root/node-$rank.done"
if ((rank==0)); then
  for ((i=1;i<nodes;i++)); do wait_for "$root/node-$i.done"; done
  python -Bu -m evolve.assess seal "$public" "$root" --raw "$raw" | tee "$root/seal.log"
  python -Bu -m evolve.assess score "$public" "$root" --raw "$raw" --digest "$(tail -n 1 "$root/seal.log")"
  touch "$root/completed"
fi
