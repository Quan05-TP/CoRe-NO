#!/usr/bin/env bash
# One of two nodes. Run the lead preparation and finalize separately.
set -euo pipefail
kind=${1:?selection or forecasts}
node=${2:?zero or one}
sim=${3:?simulation bank}
root=${4:?shared trial directory}
pin=${5:?published sha256}
[[ $node == 0 || $node == 1 ]] || exit 2
[[ $kind == selection || $kind == forecasts ]] || exit 3
IFS=, read -r -a ids <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
(( ${#ids[@]} == 4 )) || exit 4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for i in {0..3}; do
    [[ -n ${ids[i]} ]] || exit 5
    for ((j=0;j<i;j++));do [[ ${ids[i]} != "${ids[j]}" ]] || exit 5; done
done
mkdir -p "$root.slots"
children=()
for i in {0..3};do
    slot=$((node*4+i))
    CUDA_VISIBLE_DEVICES=${ids[i]} python -Bu -m observatory.h22.pipeline "slot-$kind" \
        "$sim" "$root" "$pin" --slot "$slot" --devices 8 >> "$root.slots/$kind.$slot.log" 2>&1 &
    children+=("$!")
done
code=0
for id in "${children[@]}";do wait "$id" || code=1;done
exit "$code"
