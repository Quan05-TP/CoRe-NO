#!/usr/bin/env bash
# Run once on each 4-card host using shared storage from the repository root.
set -euo pipefail
b=${1:?run directory}
offset=${2:?0 or 4}
legacy=${3:?H9 production directory}
export PYTHONPATH=".:$legacy:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ "$offset" == 0 || "$offset" == 4 ]]
[[ "$(realpath "$b/../..")" == "$(realpath "$legacy")" ]]
[[ ! -e "$b/labels" ]]
mkdir -p "$b/logs"
if [[ "$offset" == 0 && ! -e "$b/initialized" ]]; then
    test ! -e "$b/public"
    cp -r "$legacy/transit9/public" "$b/"
    cp "$legacy/transit9/pairs.npz" "$b/"
    python -Bu -m observatory.design "$b"
    for t in Acoustic RB CFD Maze; do
        python -Bu -m observatory.inputs "$b" "$t" >"$b/logs/input.$t" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    touch "$b/initialized"
fi
for i in $(seq 1 600); do
    if [[ -f "$b/initialized" ]]; then break; fi
    sleep 2
done
test -f "$b/initialized"
bash observatory/chain.sh "$b" "$offset"
if [[ "$offset" == 0 ]]; then bash observatory/finish.sh "$b"; fi
