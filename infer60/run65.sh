#!/usr/bin/env bash
# Paired H65 stages for two hosts, four visible GPUs per host and one POSIX volume.
set -euo pipefail
if (( $# < 3 )); then
  echo "Usage: bash infer60/run65.sh RUN_ROOT RANK STAGE [PUBLISHED_SHA256]" >&2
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
  checks|identity|placement|tracer|pathcheck|pathreport|lock|seal|report)
    [[ $rank == 0 ]]
    export CUDA_VISIBLE_DEVICES=""
    case "$stage" in
      checks)
        for mod in test_profiles65 test_layer65 test_orders65 test_grid65 test_stats65 test_pipeline65; do
          python -Bu -m "infer60.$mod" cpu
        done ;;
      identity) python -Bu -m infer60.identities65 . ;;
      placement) python -Bu -m infer60.coverage65 . ;;
      tracer) python -Bu -m infer60.uncoded65 . ;;
      pathcheck) python -Bu -m infer60.paths65 smoke 0 . ;;
      pathreport) python -Bu -m infer60.paths65 report 0 . ;;
      lock) python -Bu -m infer60.orders65 lock 0 . ;;
      seal)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.forecast65 seal 0 . "$stamp" ;;
      report)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.report65 . "$stamp" ;;
    esac
    exit 0 ;;
  predict|score) [[ $stamp =~ ^[a-f0-9]{64}$ ]] ;;
  input|fit|order|train|paths) ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

run_phase() {
  local dest=$1 module=$2
  shift 2
  local p="$dest/lane$slot.log" done_mark="end $slot" gpu=$card
  case "$dest" in
    comparison65a) done_mark="verified $slot 22" ;;
    reader65a) done_mark="verified $slot 8" ;;
    linear65a|audit65a|reserve65a) gpu="" ;;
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
    paths) run_phase paths65a paths65 ;;
    input) run_phase reserve65a deposit65 ;;
    train|fit)
      run_phase comparison65a match65
      run_phase reader65a match65
      run_phase design65a learn65
      if [[ $stage == train ]]; then run_phase orders65a orders65; fi ;;
    order) run_phase orders65a orders65 ;;
    predict)
      run_phase linear65a forecast65 "$stamp" &
      sub=$!
      run_phase forecast65a forecast65 "$stamp"
      wait "$sub" ;;
    score)
      run_phase reduce65a reduce65 "$stamp"
      run_phase audit65a audit65 "$stamp" &
      sub=$!
      barrier reduce65a
      run_phase stats65a statistics65 "$stamp"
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
