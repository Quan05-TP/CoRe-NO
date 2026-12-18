#!/usr/bin/env bash
# Launch from the repository root with CUDA_VISIBLE_DEVICES already assigned.
# Two hosts must use the same shared storage. Only the first host compiles
# the label-free exports and only the first host may score.
set -euo pipefail
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
raw=$1
public=$2
root=$3
rank=${4:-0}
hosts=${5:-1}
cards=${6:-1}
(( rank >= 0 && rank < hosts && hosts * cards <= 8 && cards > 0 ))
mkdir -p "$root"
if ((rank == 0)); then
  if [[ ! -f "$root/published" ]]; then
    python -B -m chronos.panel "$raw" "$public"
    touch "$root/published"
  fi
fi
wait_for() {
  local file=$1 n
  for ((n=0;n<3600;n++)); do
    if [[ -f "$file" ]]; then return 0; fi
    sleep 2
  done
  echo "Timeout waiting for $file" >&2
  exit 1
}
wait_for "$root/published"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
(( ${#devices[@]} >= cards ))
pids=()
for ((i=0;i<cards;i++)); do
  slot=$((rank*cards+i))
  CUDA_VISIBLE_DEVICES="${devices[i]}" python -Bu -m chronos.runner "$public" "$root" \
    --slot "$slot" --slots "$((cards*hosts))" > "$root/slot-$slot.log" 2>&1 &
  pids+=("$!")
done
if ((rank == 0)) && [[ ! -f "$root/analytic.done" ]]; then
  python -Bu -m chronos.experiment analytic "$public" "$root"
  touch "$root/analytic.done"
fi
for p in "${pids[@]}"; do wait "$p"; done
touch "$root/rank-$rank.done"
if ((rank == 0)); then
  for ((i=1;i<hosts;i++)); do wait_for "$root/rank-$i.done"; done
  python -Bu -m chronos.experiment seal "$public" "$root" --raw "$raw" | tee "$root/frozen.log"
  python -Bu -m chronos.experiment score "$public" "$root" --raw "$raw" \
    --digest "$(tail -n 1 "$root/frozen.log")"
fi
