#!/usr/bin/env bash
# Paired H67 stages for two hosts, four visible GPUs per host and one POSIX volume.
set -euo pipefail
if (( $# < 3 )); then
  echo "Usage: bash infer60/run67.sh RUN_ROOT RANK STAGE [PUBLISHED_SHA256]" >&2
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
        for mod in test_grid67 test_transfer67 test_history67 test_adapt67 test_pipeline67 test_score67 test_release67; do
          python -Bu -m "infer60.$mod" cpu
        done ;;
      inputs) python -Bu -m infer60.slice67 split67a 0 . ;;
      lock) python -Bu -m infer60.orders67 lock 0 . ;;
      seal)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.forecast67 seal 0 . "$stamp" ;;
      report)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.report67 . "$stamp" ;;
    esac
    exit 0 ;;
  predict|score) [[ $stamp =~ ^[a-f0-9]{64}$ ]] ;;
  input|support|fit|order|train|queue) ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

run_phase() {
  local dest=$1 module=$2
  shift 2
  local p="$dest/lane$slot.log" done_mark="end $slot" gpu=$card
  case "$dest" in
    reader67a) done_mark="verified $slot 8" ;;
    linear67a|audit67a|stage67a|exterior67a) gpu="" ;;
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
    input) run_phase stage67a slice67 ;;
    support) run_phase exterior67a support67 ;;
    train|fit)
      # Use the original sealed H66 reader checkpoints for both levels of comparison.
      run_phase reader67a match67
      run_phase design67a learn67
      if [[ $stage == train ]]; then
        barrier exterior67a
        run_phase orders67a orders67
      fi ;;
    queue)
      # Run support on CPUs while this slot finishes source training.
      run_phase exterior67a support67
      local timeout=$((SECONDS+14400))
      until grep -qs "^end $slot$" "design67a/lane$slot.log"; do
        if grep -qs '^Traceback' "design67a/lane$slot.log" || (( SECONDS > timeout )); then
          echo "Inspect design67a/lane$slot.log" >&2
          return 1
        fi
        sleep 3
      done
      barrier exterior67a
      run_phase orders67a orders67 ;;
    order) barrier exterior67a; run_phase orders67a orders67 ;;
    predict)
      run_phase linear67a forecast67 "$stamp" &
      sub=$!
      run_phase forecast67a forecast67 "$stamp"
      wait "$sub" ;;
    score)
      run_phase reduce67a reduce67 "$stamp"
      run_phase audit67a audit67 "$stamp" &
      sub=$!
      barrier reduce67a
      run_phase stats67a statistics67 "$stamp"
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
