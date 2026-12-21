#!/usr/bin/env bash
# This coordinator has no access to the held-out responses during inference.
set -euo pipefail
b=${1:?run directory}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 7>"$b/logs/final.lock"
flock -n 7 || exit 75
for i in $(seq 1 1800); do
    n=0
    for slot in 0 1 2 3 4 5 6 7; do
        if grep -Fxq "INFER COMPLETE $slot" "$b/logs/infer.$slot.log" 2>/dev/null; then
            n=$((n+1))
        fi
    done
    if [[ "$n" == 8 ]]; then
        python -Bu -m observatory.seal "$b"
        exit 0
    fi
    sleep 15
done
exit 76
