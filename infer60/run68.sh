#!/usr/bin/env bash
# Paired H68 stages for two hosts, four visible GPUs per host and one POSIX volume.
set -euo pipefail
if (( $# < 3 )); then
  echo "Usage: bash infer60/run68.sh RUN_ROOT RANK STAGE [PUBLISHED_SHA256]" >&2
  exit 2
fi
run=$(realpath -- "$1")
rank=$2
stage=$3
stamp="${4:-}"
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
[[ $rank == 0 || $rank == 1 ]]
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd -- "$run"
case "$stage" in
  checks|inputs|lock|seal|report)
    [[ $rank == 0 ]]
    export CUDA_VISIBLE_DEVICES=""
    case "$stage" in
      checks)
        for mod in test_minimax68 test_select68 test_layer68 test_adapt68 test_pipeline68 test_score68 test_release68 test_serve68; do
          python -Bu -m "infer60.$mod" cpu
        done ;;
      inputs)
        for p in Dispersive Shock Cavity seal; do python -Bu -m infer60.slice68 . "$p"; done ;;
      lock) python -Bu -m infer60.orders68 lock 0 . ;;
      seal)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.forecast68 seal 0 . "$stamp" ;;
      report)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.report68 . "$stamp" ;;
    esac
    exit 0 ;;
  predict|score) [[ $stamp =~ ^[a-f0-9]{64}$ ]] ;;
  support|fit|order|train|queue|latency) ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

run_phase() {
  local dest=$1 module=$2
  shift 2
  local p="$dest/lane$slot.log" done_mark="end $slot" gpu=$card
  case "$dest" in
    reader68a) done_mark="verified $slot 8" ;;
    linear68a|audit68a|stage68a|exterior68a) gpu="" ;;
  esac
  mkdir -p "$dest"
  if grep -qs "^$done_mark$" "$p" && ! grep -q '^Traceback' "$p"; then return 0; fi
  if [[ -e $p ]]; then
    echo "Inspect the active or incomplete log $p before retrying." >&2
    return 1
  fi
  CUDA_VISIBLE_DEVICES="$gpu" flock -n "$dest/lane$slot.lock" \
    python -Bu -m "infer60.$module" "$dest" "$slot" . "$@" >"$p" 2>&1 || return $?
  grep -q "^$done_mark$" "$p"
}

barrier() {
  local d=$1 k timeout=$((SECONDS+14400))
  for k in {0..7}; do
    until grep -qs "^end $k$" "$d/lane$k.log"; do
      if grep -qs '^Traceback' "$d/lane$k.log" || (( SECONDS > timeout )); then
        echo "Barrier on $d lane $k failed" >&2
        return 1
      fi
      sleep 3
    done
  done
}

worker() {
  local card=$1 slot=$((rank*4+$1)) sub
  case "$stage" in
    support) run_phase exterior68a support68 ;;
    latency) run_phase serving68a deploycost68 ;;
    train|fit)
      # Use the original sealed H67 reader checkpoints for both levels of comparison.
      run_phase reader68a match68
      run_phase design68a learn68
      if [[ $stage == train ]]; then
        barrier exterior68a
        run_phase orders68a orders68
      fi ;;
    queue)
      # Run support on CPUs while this slot finishes source training.
      run_phase exterior68a support68
      local timeout=$((SECONDS+14400))
      until grep -qs "^end $slot$" "design68a/lane$slot.log"; do
        if grep -qs '^Traceback' "design68a/lane$slot.log" || (( SECONDS > timeout )); then
          echo "Inspect design68a/lane$slot.log" >&2
          return 1
        fi
        sleep 3
      done
      barrier exterior68a
      run_phase orders68a orders68 ;;
    order) barrier exterior68a; run_phase orders68a orders68 ;;
    predict)
      run_phase linear68a forecast68 "$stamp" &
      sub=$!
      run_phase forecast68a forecast68 "$stamp"
      wait "$sub" ;;
    score)
      run_phase reduce68a reduce68 "$stamp"
      run_phase audit68a audit68 "$stamp" &
      sub=$!
      barrier reduce68a
      run_phase stats68a statistics68 "$stamp"
      wait "$sub" ;;
  esac
}

pid=()
for card in {0..3}; do
  worker "$card" &
  pid+=("$!")
done
ok=0
for child in "${pid[@]}"; do
  wait "$child" || ok=1
done
exit "$ok"
