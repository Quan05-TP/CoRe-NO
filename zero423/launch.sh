#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: bash zero423/launch.sh DATA OUT [--bf16] [--max-hours N]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
data=$1
out=$2
shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -u -B "$here/run.py" all --data "$data" --out "$out" --devices 0,1,2,3 --generate-ch "$@"
