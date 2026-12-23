#!/usr/bin/env bash
# Single allocation with eight visible GPUs, sharing one fresh run directory.
set -euo pipefail
root=${1:?supply a fresh work path with blind/ and development/}
phase=${2:-fresh}
[[ $phase == fresh || $phase == prepared ]] || exit 2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
(( ${#devices[@]} == 8 )) || exit 3
for i in {0..7}; do
    [[ -n ${devices[i]} ]] || exit 3
    for ((j=0; j<i; j++)); do [[ ${devices[i]} != "${devices[j]}" ]] || exit 3; done
done
mkdir -p "$root/logs"
exec 8>"$root/logs/eight.lock"
flock -n 8 || exit 4
python -B - "$root" "$phase" <<'PY'
from pathlib import Path
import sys
from observatory.h19 import matrix,rebuild
from observatory.h15 import pack
root=Path(sys.argv[1])
for k in (*matrix.PLANS,"pilot"):matrix.design(root,k)
if pack.get_digest(root/"development/validation.json")!=matrix.DEV_PIN:raise ValueError("development")
if sys.argv[2]=="fresh":rebuild.assert_open(root)
elif not (root/"repack.json").is_file():raise ValueError("supply")
PY
batch() {
    local kind=$1 i rc=0
    local -a children=()
    for i in {0..7}; do
        (
            export CUDA_VISIBLE_DEVICES="${devices[i]}"
            if [[ $kind == rebuild ]]; then
                python -Bu -m observatory.h19.rebuild "$root" "$i"
            else
                bash observatory/h19/run.sh "$root" "$root" "$i"
            fi
        ) >> "$root/logs/$kind$i.log" 2>&1 &
        children+=("$!")
    done
    for i in "${children[@]}"; do wait "$i" || rc=1; done
    return "$rc"
}
if [[ $phase == fresh ]]; then
    batch rebuild
    python -Bu -m observatory.h19.rebuild "$root" pack
fi
batch pipeline
python -Bu -m observatory.h19.seal lock "$root" "$root"
