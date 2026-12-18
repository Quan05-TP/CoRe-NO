#!/usr/bin/env bash
# Use one directory on a shared POSIX filesystem. Run from the repository
# root, with PyTorch, SciPy, NumPy, requests and the project installed.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
: "${WORK:?Set WORK to a fresh shared directory}"
export UNIFIED_SC_ROOT="$WORK/sc"
cache="$WORK/ctx"
prefix=final
case "$1" in
  prepare)
    mkdir -p "$WORK"
    python -m unified.fetch_sc development --cache "$WORK/raw" --out "$UNIFIED_SC_ROOT"
    python -m unified.panels "$cache" Drift Radiant Exchange SC --flux --context
    python -m unified.panels "$cache" Combined --flux --context --splits test
    ;;
  node)
    : "${OFFSET:?Set OFFSET to 0 or 4 for the first and second four-GPU nodes}"
    [[ "$OFFSET" == 0 || "$OFFSET" == 4 ]]
    mkdir -p "$WORK/logs"
    pids=()
    for i in 0 1 2 3; do
      slot=$((OFFSET+i))
      (
        set -e
        export CUDA_VISIBLE_DEVICES=$i
        for mode in pool loo; do
          python -u -m unified.study "$cache" "$WORK/$prefix$mode" --slot "$slot" --kind "$mode" \
            --split test --steps 3072 --batch 32768 --cap 60
        done
      ) > "$WORK/logs/$slot.log" 2>&1 &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    exit "$status"
    ;;
  commit)
    python -m unified.finalize commit "$WORK" "$prefix" "$cache"
    ;;
  score)
    : "${POOL_HASH:?Retain both hashes from commit outside the work directory}"
    : "${LOO_HASH:?Supply the second digest}"
    export UNIFIED_SC_SCORE="$WORK/score"
    python -m unified.finalize commit "$WORK" "$prefix" "$cache" | grep -Fx "sealed $POOL_HASH $LOO_HASH"
    python -m unified.fetch_sc scored --cache "$WORK/holdout" --out "$UNIFIED_SC_SCORE" \
      --commit "$WORK/${prefix}pool/seal.json" --sha256 "$POOL_HASH"
    python -m unified.finalize score "$WORK" "$prefix" "$cache" --hashes "$POOL_HASH" "$LOO_HASH"
    for mode in pool loo; do
      python -m unified.review "$WORK/$prefix$mode" --primary Transport
    done
    ;;
  *) echo 'Expected prepare, node, commit or score' >&2; exit 2 ;;
esac
