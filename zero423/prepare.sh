#!/usr/bin/env bash
# CPU preparation, to run in a private workspace before reserving GPUs.
set -euo pipefail
if [[ $# != 1 && $# != 4 ]]; then
  echo "Usage: bash zero423/prepare.sh DATA [LAKE_ROOT WEATHER_NPZ EXCLUSIONS_JSON]" >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
data=$1
mkdir -p -- "$data"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -f "$data/LK/provenance.json" ]]; then
  if [[ $# != 4 ]]; then
    echo "Provide the private LK inputs or precompiled LK folder in DATA" >&2
    exit 2
  fi
  python -B "$here/other_data.py" --raw "$2" --out "$data" LK --met "$3" --exclusions "$4"
fi
python -u -B "$here/public_data.py" LDC HX LDN HXN LR LC RP RW RN RD --raw "$data" --out "$data" --workers 2
python -u -B "$here/fetch_obs.py" --root "$data" --workers 3 --confirm
if [[ ! -d "$data/air-source/Dataset" ]]; then
  python -u -B "$here/fetch_air.py" --root "$data/air-source"
fi
for task in AR AR0 AA AG AF; do
  if [[ ! -f "$data/$task/provenance.json" ]]; then
    python -u -B "$here/other_data.py" --raw "$data/air-source/Dataset" --out "$data" "$task"
  fi
done
python -B "$here/run.py" audit --data "$data" --out "$data" --tasks LDC HX LDN HXN LR LC RP RW RN XC LK OP OD ON AR AR0 AA AG AF
