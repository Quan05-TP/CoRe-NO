#!/usr/bin/env bash
# One visible accelerator per seed. Both machines share the same experiment root.
set -euo pipefail
b=${1:?requires experiment directory}
slot=${2:?requires a seed in 0..7}
[[ $slot =~ ^[0-7]$ && -f "$b/pairs.npz" && -f "$b/queries/Maze.test.npz" ]]
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -Bu -m pathway.train "$b" mixed "$slot"
python -Bu -m pathway.train "$b" real "$slot"
python -Bu -m pathway.hybrid "$b" "$slot"
python -Bu -m pathway.infer "$b" "$slot"
