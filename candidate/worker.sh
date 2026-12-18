#!/usr/bin/env bash
# Shared experiment root in $1. Pass a global seed in $2. Pin exactly one GPU.
set -euo pipefail
base=${1:?requires a shared experiment directory}
slot=${2:?requires one seed from 0 through 7}
[[ $slot =~ ^[0-7]$ && -f "$base/pairs.npz" && -d "$base/public" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -Bu -m candidate.fit "$base/public" "$base/models" "$slot"
python -Bu -m candidate.paired "$base/public" "$base/paired" "$slot"
python -Bu -m candidate.query "$base" "$slot"
python -Bu -m candidate.posterior "$base/public" "$base/post" "$slot"
python -Bu -m candidate.postquery "$base" "$slot"
