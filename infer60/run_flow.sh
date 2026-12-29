#!/usr/bin/env bash
# Run a registered stage on one of two four-GPU hosts. Shared storage only.
set -euo pipefail
if (( $# < 3 )); then
  echo "Usage: bash infer60/run_flow.sh RUN_ROOT RANK STAGE [DIGEST]" >&2
  exit 2
fi
root=$(realpath -- "$1")
rank=$2
stage=$3
key="${4:-}"
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
export PYTHONPATH="$repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
[[ -d $root && $rank =~ ^[01]$ ]]
cd -- "$root"

case $stage in
  lock61|lock62|seal61|seal62|report61|report62|lock63|seal63|report63|confirm61)
    [[ $rank == 0 ]]
    if [[ $stage != lock* && $stage != confirm61 ]]; then
      [[ $key =~ ^[0-9a-f]{64}$ ]]
    fi
    case $stage in
      lock61) exec python -Bu -m infer60.prospect lock 0 . ;;
      lock62) exec python -Bu -m infer60.orders62 lock 0 . ;;
      seal61) exec python -Bu -m infer60.companion seal 0 . "$key" ;;
      seal62) exec python -Bu -m infer60.forecast62 seal 0 . "$key" ;;
      report61) exec python -Bu -m infer60.report61 . "$key" ;;
      report62) exec python -Bu -m infer60.report62 . "$key" ;;
      lock63) exec python -Bu -m infer60.orders63 lock 0 . ;;
      seal63) exec python -Bu -m infer60.forecast63 seal 0 . "$key" ;;
      report63) exec python -Bu -m infer60.report63 . "$key" ;;
      confirm61) exec python -Bu -m infer60.verify61 compare 0 . ;;
    esac ;;
  predict61|predict62|score61|score62|predict63|score63) [[ $key =~ ^[0-9a-f]{64}$ ]] ;;
  input61|probe61|order61|input62|test62|train62|order62|probe62|input63|order63|probe63|recovery63) ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

lane() {
  local folder=$1 module=$2
  shift 2
  mkdir -p "$folder"
  local log="$folder/lane$j.log"
  local keep="end $j"
  if [[ $folder == reader62a ]]; then keep="verified $j 12"; fi
  if [[ $folder == purchase62a ]]; then keep="verified $j"; fi
  if [[ -f $log ]] && grep -qE "^$keep( |$)" "$log" && ! grep -q '^Traceback' "$log"; then return 0; fi
  if [[ -e $log ]]; then
    echo "Check active or incomplete stage $log before restart" >&2
    return 3
  fi
  local selected=$d
  if [[ $folder == linear* || $folder == ref61a ]]; then selected="";fi
  CUDA_VISIBLE_DEVICES=$selected flock -n "$folder/lane$j.lock" \
    python -Bu -m "infer60.$module" "$folder" "$j" . "$@" >>"$log" 2>&1 || return $?
  grep -qE "^$keep( |$)" "$log"
}

barrier() {
  local i limit=$((SECONDS+14400))
  for ((i=0;i<8;i++));do
    until grep -qs "^end $i$" "$1/lane$i.log";do
      if grep -qs '^Traceback' "$1/lane$i.log" || ((SECONDS>limit));then return 4;fi
      sleep 3
    done
  done
}

work() {
  local d=$1
  local j=$((rank*4+d))
  local p rc=0
  case $stage in
    input61) lane fetch61a holdout ;;
    probe61) lane guard61a guard_test; lane ambiguity61a ambiguity61 ;;
    order61) lane orders61a prospect ;;
    predict61)
      lane ref61a companion "$key" &
      p=$!
      lane forecast61a companion "$key" || rc=$?
      wait "$p" || rc=$?
      return "$rc" ;;
    score61)
      lane outcome61a outcome "$key"
      barrier outcome61a
      lane stats61a inference61 "$key"
      lane check61a verify61 ;;
    input63) lane fetch63a steward63 ;;
    order63) lane orders63a orders63 ;;
    probe63) lane probe63a probe63 ;;
    recovery63) lane recovery63a recovery63 ;;
    input62) lane fetch62b volume ;;
    test62) lane brute62a test_innovation ;;
    train62)
      lane reader62a train62 all
      lane purchase62a acquire62 ;;
    order62) lane orders62a orders62 ;;
    probe62) lane probe62a probe62 ;;
    predict62|predict63)
      local gen=${stage#predict}
      lane "linear${gen}a" "forecast${gen}" "$key" &
      p=$!
      lane "forecast${gen}a" "forecast${gen}" "$key" || rc=$?
      wait "$p" || rc=$?
      return "$rc" ;;
    score62|score63)
      local gen=${stage#score}
      lane "reduce${gen}a" "reduce${gen}" "$key"
      barrier "reduce${gen}a"
      lane "stats${gen}a" "inference${gen}" "$key"
      lane "check${gen}a" "verify${gen}" "$key" ;;
  esac
}
ids=()
for ((i=0;i<4;i++));do
  work "$i" &
  ids+=("$!")
done
rc=0
for id in "${ids[@]}";do wait "$id" || rc=1;done
exit "$rc"
