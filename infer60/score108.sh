#!/usr/bin/env bash
# Run after the prediction digest is recorded. Share the same working
# directory with launch106. No GPU needed. Pass the frozen digest.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
key=$1
size=${2:-8}
test "$size" -ge 1 && test "$size" -le 36
[[ "$key" =~ ^[0-9a-f]{64}$ ]]
test "$(sha256sum pred96a/seal107.json | cut -d' ' -f1)" = "$key"
red=reduction108a
report=report108a
mkdir -p "$red" "$report"

grid() {
  local stage=$1 dest=$2 id rc=0
  local -a proc=()
  for ((id=0;id<size;id++));do
    python -Bu -m "infer60.$stage" "$dest" . "$key" "$id" "$size" >"$dest/$stage-$id.log" 2>&1 &
    proc+=($!)
  done
  for pid in "${proc[@]}";do wait "$pid" || rc=1;done
  return "$rc"
}
python -Bu -m infer60.trial108 .
python -Bu -m infer60.audit108 trial .
grid reduce108 "$red"
python -Bu -m infer60.estimate108 "$report" . "$key" >"$report/public.log" 2>&1 &
p1=$!
python -Bu -m infer60.pairs108 "$report" . "$key" >"$report/pairs.log" 2>&1 &
p2=$!
rc=0
grid audit108 "$report" || rc=1
wait "$p1" || rc=1
wait "$p2" || rc=1
test "$rc" = 0
python -Bu -m infer60.audit108 "$report" . "$key" "$size"
