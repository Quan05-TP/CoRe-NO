#!/usr/bin/env bash
# Two four-GPU hosts. One private POSIX volume, shared by both ranks.
set -euo pipefail
if (( $# < 3 )); then
  echo 'bash infer60/run69.sh ABSOLUTE_RUN_ROOT RANK STAGE [PUBLISHED_SHA256]' >&2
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
        for mod in test_pipeline69 test_score69 test_release69; do python -Bu -m "infer60.$mod" cpu; done ;;
      inputs)
        for p in Wave Heat Reaction Vortex; do
          python -Bu -m infer60.vault69 . "$p"
          python -Bu -m infer60.slice69 . "$p"
        done
        python -Bu -m infer60.slice69 . seal ;;
      lock) python -Bu -m infer60.orderbook69 lock 0 . ;;
      seal)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.response69 seal 0 . "$stamp" ;;
      report)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.report69 . "$stamp" ;;
      timings) python -Bu -m infer60.service69 collect 0 . ;;
    esac
    exit 0 ;;
  predict|score) [[ $stamp =~ ^[a-f0-9]{64}$ ]] ;;
  inputfit|fit|support|order|latency|queue) ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

run_phase() {
  local dest=$1 module=$2
  shift 2
  local p="$dest/lane$slot.log" done_mark="end $slot" gpu=$card
  case "$dest" in
    carrylinear69a|independent69a|exterior69a) gpu="" ;;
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
    inputfit|fit|queue)
      run_phase world69a world69
      run_phase scenes69a episodes69
      if [[ $stage == inputfit ]];then return;fi
      barrier scenes69a
      if [[ $stage == queue ]];then
        run_phase exterior69a support69 &
        sub=$!
      fi
      run_phase fresh69a fresh69
      run_phase adapters69a meta69
      run_phase purchase69a choose69
      if [[ $stage == queue ]];then
        wait "$sub"
        barrier exterior69a
        run_phase carryorders69a orders69
        run_phase orders69a orderbook69
      fi ;;
    support) run_phase exterior69a support69 ;;
    order)
      barrier exterior69a
      run_phase carryorders69a orders69
      run_phase orders69a orderbook69 ;;
    predict)
      run_phase carrylinear69a response69 "$stamp" &
      sub=$!
      run_phase response69a response69 "$stamp"
      run_phase carryforecast69a response69 "$stamp"
      wait "$sub" ;;
    score)
      run_phase reduce69a reduce69 "$stamp"
      run_phase independent69a audit69 "$stamp" &
      sub=$!
      barrier reduce69a
      run_phase stats69a statistics69 "$stamp"
      wait "$sub" ;;
    latency) run_phase serving69a service69 ;;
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
