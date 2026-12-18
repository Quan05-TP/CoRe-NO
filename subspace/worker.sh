#!/usr/bin/env bash
# One worker for each global seed. Use a fresh output directory shared across nodes.
set -euo pipefail
b=${1:?requires experiment directory}
slot=${2:?requires a seed in 0..7}
[[ $slot =~ ^[0-7]$ && -f "$b/pairs.npz" && -f "$b/queries/Shear.test.npz" ]]
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -Bu -m subspace.train "$b" mixed "$slot"
python -Bu -m subspace.train "$b" real "$slot"
python -Bu -m subspace.predict "$b" "$slot"
python -Bu -m subspace.local "$b" "$slot"
python -Bu -m subspace.extra "$b" "$slot"
