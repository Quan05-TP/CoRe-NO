#!/usr/bin/env bash
# Use on both four-device nodes with a common home and PYTHONPATH.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
root=pred110a
log=$root/log
mkdir -p "$log"
enough() {
   local kind=$1 number=$2
   test "$(find "$root/public/$kind" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l)" = "$number"
}
wait_for() {
   for ((j=0;j<5000;j++));do
     if "$@";then return 0;fi
     sleep 4
   done
   echo failed timeout "$@"
   return 1
}
all_state() {
   for a in common linear exterior free frozen base;do enough "$a" 10 || return 1;done
}
start() {
    local label=$1
    shift
    local name="$log/$label$i"
    if test -e "$name.ok";then return 0;fi
    echo start "$label" "$i" "$(date -u)"
    if python -Bu -m "infer60.$1" "${@:2}" >>"$name.log" 2>&1;then
      touch "$name.ok"
      echo done "$label" "$i" "$(date -u)"
    else
      echo failed "$label" "$i" "$(date -u)"
      return 2
    fi
}
if test "$1" = node;then
    test "$2" = 0 || test "$2" = 1
    for s in {0..3};do
        slot=$((4*$2+s))
        for a in cpu gpu last;do
            f=$log/worker_$a$slot
            nohup flock -n "$f.lock" bash "$0" "$a" "$slot" >>"$f.log" 2>&1 </dev/null &
            echo "$a" "$slot" $!
        done
    done
elif test "$1" = cpu;then
    export CUDA_VISIBLE_DEVICES=""
    i=$2
    start linear apply110 linear . "$i"
elif test "$1" = gpu;then
    i=$2
    wait_for test -s "train118a/log/slot$i.log"
    wait_for test -e "train118a/log/fit$i.ok"
    export CUDA_VISIBLE_DEVICES=$((i%4))
    start common dispatch132 common . "$i"
    start exterior dispatch132 exterior . "$i"
    start donor apply110 donor . "$i"
    if enough common 10 && enough linear 10;then start neural apply110 neural . "$i";fi
    start states dispatch132 states . "$i"
    wait_for enough common 10
    wait_for enough linear 10
    start neural apply110 neural . "$i"
    # Fresh readers are admitted only after the selection digest has
    # been committed externally. No labels are available in this pipeline.
    wait_for test -s "$root/reader.key"
    start full read132 full . "$i" "$(cat "$root/reader.key")"
elif test "$1" = last;then
    export CUDA_VISIBLE_DEVICES=""
    i=$2
    wait_for all_state
    wait_for test -e "$log/donor$i.ok"
    wait_for test -e "$log/neural$i.ok"
    start last apply110 last . "$i"
    wait_for test -e "$log/full$i.ok"
    wait_for test -s "$root/policy.key"
    start new read132 new . "$i" "$(cat "$root/policy.key")"
else exit 3
fi
