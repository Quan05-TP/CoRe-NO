#!/usr/bin/env bash
# Two four-GPU hosts. One private POSIX volume, shared by both ranks.
set -euo pipefail
if (( $# < 3 )); then
  echo 'bash infer60/run70.sh ABSOLUTE_RUN_ROOT RANK STAGE [PUBLISHED_SHA256]' >&2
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
  checks|inputs|lock|seal|report|timings)
    [[ $rank == 0 ]]
    export CUDA_VISIBLE_DEVICES=""
    case "$stage" in
      checks)
        python -Bu -m infer60.test_score70
        python -Bu -m infer60.test_hull70 ;;
      inputs)
        python -Bu -m infer60.fetch70 .
        python -Bu -m infer60.holdout70 . Seismic
        python -Bu -m infer60.holdout70 . Geometry
        python -Bu -m infer60.holdout70 . lock ;;
      lock) python -Bu -m infer60.lock70 lock 0 . ;;
      seal)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.readout70 seal 0 . "$stamp" ;;
      report)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.report70 . "$stamp" ;;
      timings) python -Bu -m infer60.serving70 collect 0 . ;;
    esac
    exit 0 ;;
  predict|score) [[ $stamp =~ ^[a-f0-9]{64}$ ]] ;;
  fields|fit|support|order|latency|queue) ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

run_phase() {
  local dest=$1 module=$2
  shift 2
  local p="$dest/lane$slot.log" done_mark="end $slot" gpu=$card
  case "$dest" in
    reference70a|audit70a|support70a) gpu="" ;;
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
  local d=$1 k timeout=$((SECONDS+18000))
  for k in {0..7};do
    until grep -qs "^end $k$" "$d/lane$k.log";do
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
    fields|fit|queue)
      run_phase fields70a fields70
      if [[ $stage == fields ]];then return;fi
      barrier fields70a
      if [[ $stage == queue ]];then
        run_phase support70a support70 &
        sub=$!
      fi
      run_phase mechanics70a mechanics70
      run_phase surface70a pay70
      run_phase regret70a ask70
      if [[ $stage == queue ]];then
        wait "$sub"
        barrier support70a
        run_phase orders70a lock70
      fi ;;
    support) run_phase support70a support70 ;;
    order)
      barrier support70a
      run_phase orders70a lock70 ;;
    predict)
      run_phase reference70a compare70 "$stamp" &
      sub=$!
      run_phase read70a readout70 "$stamp"
      wait "$sub" ;;
    score)
      run_phase reduce70a reduce70 "$stamp"
      run_phase audit70a audit70 "$stamp" &
      sub=$!
      barrier reduce70a
      run_phase stats70a statistics70 "$stamp"
      wait "$sub" ;;
    latency) run_phase serving70b serving70 ;;
  esac
}
pid=()
for card in {0..3};do
  worker "$card" &
  pid+=("$!")
done
ok=0
for child in "${pid[@]}";do wait "$child" || ok=1;done
exit "$ok"
