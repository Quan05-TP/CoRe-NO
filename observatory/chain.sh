#!/usr/bin/env bash
# Run four independent slots on one host. Use 0 and 4 on the two hosts.
set -euo pipefail
root=${1:?run directory}
offset=${2:?0 or 4}
[[ "$offset" == 0 || "$offset" == 4 ]]
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$root/logs"
for gpu in 0 1 2 3; do
    slot=$((gpu+offset))
    (
        flock -n 8 || exit 75
        export CUDA_VISIBLE_DEVICES=$gpu
        # If a replay is active its descriptor is released after its last job.
        exec 9>"$root/logs/scale.$slot.lock"
        flock -w 5400 9
        for stage in scale train infer; do
            marker="$root/logs/$stage.$slot"
            if ! grep -Fxq "${stage^^} COMPLETE $slot" "$marker.log" 2>/dev/null; then
                echo "$(date -u +%FT%TZ) $stage $slot"
                python -Bu -m "observatory.$stage" "$root" "$slot" >> "$marker.log" 2>&1
                grep -Fxq "${stage^^} COMPLETE $slot" "$marker.log"
            fi
        done
        echo "$(date -u +%FT%TZ) finished $slot"
    ) 8>"$root/logs/chain.$slot.lock" &
    pids[$gpu]=$!
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
