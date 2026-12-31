#!/usr/bin/env bash
# Run once per allocated node, with the same working directory on GPFS.
# No scoring or test feedback in this pipeline.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
root=pred96a
key=67e0b44d68e5d688aa0aa10d424a36d5a0c343c408d555e10163a3de50c559c3
mkdir -p "$root/log"
run() {
  local kind=$1 index=$2
  shift 2
  local file=$root/log/$kind$index
  if test -f "$file.ok";then return;fi
  echo "start $kind $index" "$(date -u)"
  if python -Bu -m "infer60.$1" "$root" "$index" . "${@:2}" >>"$file.log" 2>&1;then
    touch "$file.ok"
    echo "done $kind $index" "$(date -u)"
  else
    echo "failed $kind $index" "$(date -u)"
    return 1
  fi
}

all_done() {
  for kind in "$@";do
    for lane in {0..7};do test -e "$root/log/$kind$lane.ok" || return 1;done
  done
}

if test "$1" = cpu;then
  export CUDA_VISIBLE_DEVICES=""
  run linear "$2" common96 linear "$key" 8
elif test "$1" = gpu;then
  i=$2
  export CUDA_VISIBLE_DEVICES=$((i%4))
  if test "${3:-}" = wait;then
    for ((j=0;j<1000;j++));do
      if [[ "$i" = 2 || "$i" = 3 ]];then
        grep -qs "^end $i$" time105a/lane$i.log && break
        grep -qs "Error:" time105a/lane$i.log && break
      else
        grep -qs "^end $i$" scaled103a/lane$i.log && break
        grep -qs "Error:" scaled103a/lane$i.log && break
      fi
      sleep 3
    done
  fi
  run common "$i" common96 common "$key" 8
  run exterior "$i" state105 exterior
  run donor "$i" donor106
  # Keep each worker independent as long as possible. Other nodes' files
  # are necessary only for the neural and combined readouts.
  if all_done linear common;then run neural "$i" common96 neural "$key" 8;fi
  run free "$i" state105 free
  if all_done linear common;then run neural "$i" common96 neural "$key" 8;fi
  run frozen "$i" state105 frozen
  run base "$i" state105 base
  for ((j=0;j<2400;j++));do
    if all_done linear common;then break;fi
    sleep 5
  done
  all_done linear common
  run neural "$i" common96 neural "$key" 8
elif test "$1" = combine;then
  export CUDA_VISIBLE_DEVICES=""
  i=$2
  for ((j=0;j<9600;j++));do
    if all_done linear common free base frozen exterior && test -e "$root/log/neural$i.ok" && test -e "$root/log/donor$i.ok";then
      run last "$i" final106
      exit 0
    fi
    sleep 5
  done
  exit 1
elif test "$1" = node;then
  test "$2" = 0 || test "$2" = 1
  for gpu in {0..3};do
    slot=$((4*$2+gpu))
    for kind in cpu gpu combine;do
      p=$root/log/worker_${kind}_$slot
      nohup flock -n "$p.lock" bash "$0" "$kind" "$slot" "${3:-}" >>"$p.log" 2>&1 </dev/null &
      echo "$kind $slot $!"
    done
  done
else
  exit 2
fi
