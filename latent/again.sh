#!/usr/bin/env bash
# Replicate H3 weights. Fit new Signed controls once on H4, reuse on H5.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
raw=$1
base=$2
models=$3
innovation=$4
mode=$5
rank=${6:-0}
nodes=${7:-1}
cards=${8:-8}
(( nodes * cards == 8 && cards > 0 && rank >= 0 && rank < nodes ))
[[ "$mode" = fit || "$mode" = reuse ]]
IFS=, read -ra gpu <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
(( ${#gpu[@]} >= cards ))
mkdir -p "$base"
pub="$base/public"
out="$base/result"
extra="$base/signed"
wait_for() {
  for ((i=0;i<1800;i++)); do
    if test -f "$1"; then return; fi
    sleep 2
  done
  echo "Timeout waiting for $1" >&2
  exit 1
}
if ((rank==0)); then
  test ! -e "$base/ready"
  python -B -m evolve.panel "$raw" "$pub"
  touch "$base/ready"
fi
wait_for "$base/ready"
jobs=()
for ((g=0;g<cards;g++)); do
  slot=$((rank*cards+g))
  (
    export CUDA_VISIBLE_DEVICES="${gpu[g]}"
    if [[ "$mode" = fit ]]; then python -Bu -m latent.signed "$pub" "$innovation" "$slot"; fi
    for stage in first second; do
      python -Bu -m latent.predict "$stage" "$pub" "$out" "$models" --slot "$slot"
    done
    python -Bu -m latent.extra predict "$pub" "$extra" "$innovation" --slot "$slot"
  ) > "$base/log-$slot" 2>&1 &
  jobs+=("$!")
done
if ((rank==0)); then python -Bu -m latent.predict cpu "$pub" "$out" "$models"; fi
for job in "${jobs[@]}"; do wait "$job"; done
touch "$base/done-$rank"
if ((rank==0)); then
  for ((r=0;r<nodes;r++)); do wait_for "$base/done-$r"; done
  pin=$(python -B -m latent.score "$raw" "$pub" "$out" "$models")
  echo "$pin" | tee "$base/lock.sha256"
  python -B -m latent.score "$raw" "$pub" "$out" "$models" --digest "$pin"
  python -B -m phase.audit_arrays "$raw" "$out"
  python -B -m latent.package "$base"
  python -B -m latent.extra evaluate "$raw" "$extra" "$out"
  python -B -m phase.audit_arrays "$raw" "$extra"
  python -B -m latent.inspect_signed "$raw" "$extra" "$pub"
fi
