#!/usr/bin/env bash
# After public predictions on a lane finish, profile on source records.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
dst=timing134a
if test "$1" = node;then
    test "$2" = 0 || test "$2" = 1
    mkdir -p "$dst"
    for k in {0..3};do
        i=$((4*$2+k))
        f=$dst/log$i
        if test -s "$dst/slot$i.json";then continue;fi
        nohup flock -n "$f.lock" bash "$0" slot "$i" >>"$f.log" 2>&1 </dev/null &
        echo timing "$i" $!
    done
elif test "$1" = slot;then
    i=$2
    export CUDA_VISIBLE_DEVICES=$((i%4))
    for ((j=0;j<3500;j++));do
        if test -e "pred110a/log/full$i.ok" && test -s pred110a/policy.key;then break;fi
        sleep 5
    done
    test -e "pred110a/log/full$i.ok"
    key=$(cat pred110a/policy.key)
    echo begin "$i" "$(date -u)"
    python -Bu -m infer60.latency134 "$dst" . "$i" "$key"
    echo end "$i" "$(date -u)"
else exit 2
fi
