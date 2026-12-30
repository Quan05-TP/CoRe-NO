#!/usr/bin/env bash
# Two four-GPU hosts. One private POSIX volume, shared by both ranks.
set -euo pipefail
if (( $# < 3 )); then
  echo 'bash infer60/run71.sh ABSOLUTE_RUN_ROOT RANK STAGE [PUBLISHED_SHA256]' >&2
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
  inputs|checks|lock|seal|report)
    [[ $rank == 0 ]]
    export CUDA_VISIBLE_DEVICES=""
    case "$stage" in
      inputs)
        python -Bu -m infer60.fetch71 .
        python -Bu -m infer60.roles71 . ;;
      checks) python -Bu -m infer60.test_transfer71 ;;
      lock|seal)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.transfer71 "$stage" 0 . "$stamp" ;;
      report)
        [[ $stamp =~ ^[a-f0-9]{64}$ ]]
        python -Bu -m infer60.report71 . "$stamp" ;;
    esac
    exit 0 ;;
  order|predict|score) [[ $stamp =~ ^[a-f0-9]{64}$ ]] ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

run_phase() {
  local dest=$1 module=$2
  shift 2
  local p="$dest/lane$slot.log" done_mark="end $slot" gpu=$card
  case "$dest" in
    reference71a|audit71a|support71a) gpu="" ;;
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

worker() {
  local card=$1 slot=$((rank*4+$1)) sub
  case "$stage" in
    order)
      run_phase support71a transfer71 "$stamp" &
      sub=$!
      run_phase order71a transfer71 "$stamp"
      wait "$sub" ;;
    predict)
      run_phase reference71a transfer71 "$stamp" &
      sub=$!
      run_phase read71a transfer71 "$stamp"
      wait "$sub" ;;
    score)
      run_phase reduce71a score71 "$stamp"
      run_phase audit71a score71 "$stamp" ;;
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
