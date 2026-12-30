#!/usr/bin/env bash
set -euo pipefail
run=${1:?shared cluster workspace}
stage=${2:?theory, base or evaluate}
key=${3:-}
cd "$run"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
mkdir -p front66a decode66a
declare -a pids=()
case "$stage" in
theory)
  for g in 14 4 check; do
    python -Bu -m infer60.front66 . "$g" >"front66a/start$g.log" 2>&1 &
    pids+=("$!")
  done ;;
base)
  for g in 14 4; do
    python -Bu -m infer60.front_read66 . base "$g" >"decode66a/base$g.log" 2>&1 &
    pids+=("$!")
  done ;;
evaluate)
  test "${#key}" = 64
  for slot in {0..7}; do
    python -Bu -m infer60.front_read66 . "$slot" "$key" >"decode66a/lane$slot.log" 2>&1 &
    pids+=("$!")
  done ;;
*) exit 2 ;;
esac
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if test "$failed" != 0; then exit "$failed"; fi
if test "$stage" = evaluate; then python -Bu -m infer60.front_read66 . release "$key"; fi
