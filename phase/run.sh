#!/usr/bin/env bash
# From repository root. Both ranks use one new, shared, writable directory.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
raw=$1
second=$2
base=$3
rank=${4:-0}
nodes=${5:-1}
cards=${6:-8}
(( nodes*cards == 8 && rank >= 0 && rank < nodes && cards > 0 ))
IFS=, read -ra gpu <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
(( ${#gpu[@]} >= cards ))
mkdir -p "$base"
pub="$base/public"
q="$base/second_public"
main="$base/H1"
extra="$base/relative"
prior="$base/shared"
rev="$base/reverse"
frozen="$base/frozen"
h2="$base/H2"
wait_on() {
  for ((i=0;i<3600;i++)); do
    if [[ -f "$1" ]]; then return; fi
    sleep 2
  done
  echo "Timeout waiting for $1" >&2
  exit 1
}
if ((rank==0)); then
  mkdir -p "$main" "$extra" "$prior" "$rev" "$frozen" "$h2"
  python -B -m evolve.panel "$raw" "$pub"
  touch "$base/ready"
fi
wait_on "$base/ready"
jobs=()
for ((j=0;j<cards;j++)); do
  s=$((rank*cards+j))
  (
    export CUDA_VISIBLE_DEVICES="${gpu[j]}"
    python -Bu -m phase.worker "$pub" "$main" "$s"
    python -Bu -m phase.robust "$pub" "$extra" "$s"
    python -Bu -m phase.prior "$pub" "$prior" "$s"
    python -Bu -m phase.reverse "$pub" "$rev" "$s"
    python -Bu -m phase.train_confirm "$pub" "$frozen" "$s"
  ) > "$base/train-$s.log" 2>&1 &
  jobs+=("$!")
done
if ((rank==0)); then
  python -Bu -m phase.assess analytic "$pub" "$main"
fi
for job in "${jobs[@]}"; do wait "$job"; done
touch "$base/train-$rank.done"
if ((rank==0)); then
  for ((r=0;r<nodes;r++)); do wait_on "$base/train-$r.done"; done
  python -B -m evolve.panel "$second" "$q"
  touch "$base/query"
fi
wait_on "$base/query"
jobs=()
for ((j=0;j<cards;j++)); do
  s=$((rank*cards+j))
  CUDA_VISIBLE_DEVICES="${gpu[j]}" python -Bu -m phase.holdout query "$second" "$q" "$h2" "$frozen" --slot "$s" > "$base/query-$s.log" 2>&1 &
  jobs+=("$!")
done
if ((rank==0)); then
  python -Bu -m phase.holdout analytic "$second" "$q" "$h2" "$frozen"
fi
for job in "${jobs[@]}"; do wait "$job"; done
touch "$base/query-$rank.done"
if ((rank==0)); then
  for ((r=0;r<nodes;r++)); do wait_on "$base/query-$r.done"; done
  a=$(python -B -m phase.assess seal "$pub" "$main" --raw "$raw")
  b=$(python -B -m phase.summary "$raw" "$pub" "$main" "$extra")
  c=$(python -B -m phase.holdout seal "$second" "$q" "$h2" "$frozen")
  printf '%s\n' "$a" "$b" "$c" | tee "$base/frozen.txt"
  python -Bu -m phase.assess score "$pub" "$main" --raw "$raw" --digest "$a"
  python -Bu -m phase.summary "$raw" "$pub" "$main" "$extra" --digest "$b"
  python -Bu -m phase.matched "$raw" "$pub" "$prior" "$rev"
  python -Bu -m phase.holdout score "$second" "$q" "$h2" "$frozen" --digest "$c"
  touch "$base/complete"
fi
