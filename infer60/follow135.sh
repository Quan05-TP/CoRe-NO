#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
root=replay135a
if test "$1" = node;then
    test "$2" = 0 || test "$2" = 1
    mkdir -p "$root"
    for k in {0..3};do
        i=$((4*$2+k))
        f=$root/log$i
        if test -s "$root/log$i.ok";then continue;fi
        nohup flock -n "$f.lock" bash "$0" slot "$i" >>"$f.log" 2>&1 </dev/null &
        echo replay "$i" $!
    done
elif test "$1" = slot;then
    i=$2
    export CUDA_VISIBLE_DEVICES=$((i%4))
    for ((j=0;j<3800;j++));do
        if test -s "timing134a/slot$i.json";then break;fi
        sleep 5
    done
    test -s "timing134a/slot$i.json"
    echo begin "$i" "$(date -u)"
    python -Bu -m infer60.replay135 "$root" . "$i"
    touch "$root/log$i.ok"
    echo end "$i" "$(date -u)"
else exit 2
fi
