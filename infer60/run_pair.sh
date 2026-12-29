#!/usr/bin/env bash
# Start the same phase on each of the two four-GPU nodes, using rank 0 or 1.
set -euo pipefail
if (( $# < 3 )); then
  echo "Usage: bash infer60/run_pair.sh DIRECTORY RANK PHASE [SHA256]" >&2
  exit 2
fi
root=$(realpath -- "$1")
rank=$2
phase=$3
key=${4:-}
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
export PYTHONPATH="$repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
[[ -d $root && $rank =~ ^[01]$ ]]
cd -- "$root"
case $phase in
  banks) module=rebuild ;;
  collect) module=data ;;
  verify) module=finish_data ;;
  train|fit|pilot|inspect|predict|score|probes) module=sequence ;;
  audit|lock|seal|report)
    [[ $rank == 0 ]]
    case $phase in
      audit) exec python -Bu -c 'from infer60.registry import audit,Path; audit(Path("."))' ;;
      lock) exec python -Bu -m infer60.orders lock 0 . "$key" ;;
      seal) exec python -Bu -m infer60.forecast seal 0 . "$key" ;;
      report) exec python -Bu -m infer60.report . "$key" ;;
    esac ;;
  *) echo "Unknown phase $phase" >&2; exit 2 ;;
esac
case $phase in
  pilot|predict|score) [[ $key =~ ^[a-f0-9]{64}$ ]] ;;
esac
if [[ $phase == train ]]; then phase=fit; fi
dest="run60_$phase"
if [[ $phase == collect ]]; then dest=collect60a; fi
if [[ $phase == verify ]]; then
  for ((d=0;d<4;d++)); do
    j=$((4*rank+d))
    test -f "collect60a/lane$j.lock"
  done
fi
mkdir -p "$dest"
pids=()
for ((d=0;d<4;d++)); do
  j=$((4*rank+d))
  log="$dest/lane$j.log"
  if [[ -f "$log" ]] && grep -qx "end $j" "$log"; then continue; fi
  if [[ -e "$log" && $phase != verify ]]; then
    echo "An earlier attempt exists at $log. Check its status before resuming." >&2
    exit 3
  fi
  extra=()
  if [[ $module == sequence ]]; then extra=("$phase" "$key"); fi
  CUDA_VISIBLE_DEVICES="$d" flock -n "$dest/lane$j.lock" \
      python -Bu -m "infer60.$module" "$dest" "$j" . "${extra[@]}" >>"$log" 2>&1 &
  pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"
