#!/usr/bin/env bash
# Execute on a trusted offline curator with network access for archive import.
set -euo pipefail
root=${1:?curator directory}
prior=${2:?H14 curator root containing acoustic/initial.json}
stage=${3:?clean staging directory for anonymous inputs}
n=${4:-6}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=.:${PYTHONPATH-}
h(){ python -Bu -m "observatory.h15.$1" "${@:2}"; }
h acoustic "$root/acoustic" --workers "$n"
h acoustic "$root/acoustic" --workers "$n" --supplement
h acoustic "$root/acoustic" --workers "$n" --supplement --velocity
for split in test train dev extra; do
  h rbc "$root/rbc" --part "$split" --workers "$n"
done
h curate "$root" "$prior" RB FreshRB oldDev MoreRB Acoustic MoreWave
h wide "$root" "$prior" Acoustic MoreWave RB FreshRB MoreRB
h velocity "$root" "$prior" Acoustic MoreWave RB FreshRB MoreRB
h holdout "$root"
h maze "$root" "$n"
python -B -c 'from pathlib import Path; import sys; from observatory.h15 import holdout,protocol; holdout.stress(Path(sys.argv[1]),protocol.PLANS)' "$root"
h windows "$root" "$n"
h stage "$root" "$stage"
