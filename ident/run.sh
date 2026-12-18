#!/usr/bin/env bash
# Run from the repository root. BASE is shared by all workers.
set -euo pipefail
base=${1:?pass a fresh experiment directory}
mode=${2:-all}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$base"
py() { python -Bu -m "ident.$1" "${@:2}"; }
prepare_data() {
    py earth --out "$base/external"
    py solid --out "$base/external"
    py public_grid --out "$base/external" --tasks CFD Acoustic RB --host "${HF_HOST:-huggingface.co}"
    py panels "$base/external" "$base/idData" AIR MSLP SST Solid Acoustic RB CFD
    py pure "$base/external" "$base/pure"
    py crossfield "$base/external" "$base/cross"
    py ambiguity "$base/idData" --out "$base/ambiguity"
    py ambiguity "$base/cross" --out "$base/ambiguityX" --tasks RBv WaveNext FlowNext
}
slot_worker() {
    local slot=$1
    local layout
    for layout in dense sparse; do
        py runner "$base/idData/$layout" "$base/idF$layout" --slot "$slot" --split test \
            --steps 2048 --batch 64 --budget 90 \
            --arms Mean Harmonic Ridge KRR GP POD UNet FNO DeepONet MLP Resolve Single NoScreen NoSpace Uniform
    done
    for layout in dense sparse; do
        py zero "$base/idData" "$base/pure" "$base/idZ2$layout" --slot "$slot" --layout "$layout"
    done
    py tail "$base" --slot "$slot"
}
workers() {
    local offset=$1 count=$2 slot p failed=0
    local -a pids=()
    mkdir -p "$base/logs"
    for ((i=0; i<count; i++)); do
        slot=$((offset+i))
        (export CUDA_VISIBLE_DEVICES=$i
         slot_worker "$slot") > "$base/logs/$slot.log" 2>&1 &
        pids+=("$!")
    done
    for p in "${pids[@]}"; do
        wait "$p" || failed=1
    done
    return "$failed"
}
freeze_all() {
    local kind layout
    for kind in within transfer probe; do
        for layout in dense sparse; do
            py finalize freeze "$base" "$kind" "$layout"
        done
    done
    (cd "$base" && sha256sum {within,transfer,probe}_{dense,sparse}/frozen.json) > "$base/commitments.sha256"
    cat "$base/commitments.sha256"
}
score_all() {
    local kind layout hash
    (cd "$base" && sha256sum --check commitments.sha256)
    for kind in within transfer probe; do
        for layout in dense sparse; do
            hash=$(awk -v key="${kind}_${layout}/frozen.json" '$2==key {print $1}' "$base/commitments.sha256")
            py finalize evaluate "$base" "$kind" "$layout" --digest "$hash"
            py stress "$base/${kind}_${layout}"
            py parameters "$base/${kind}_${layout}"
            py localize "$base" "${kind}_${layout}"
        done
    done
    py digest "$base" "$base/summary"
}
case "$mode" in
    prepare) prepare_data ;;
    train) workers "${3:-0}" "${4:-8}" ;;
    freeze) freeze_all ;;
    score) score_all ;;
    all) prepare_data; workers 0 8; freeze_all; score_all ;;
    *) echo 'Modes are prepare, train, freeze, score or all' >&2; exit 2 ;;
esac
