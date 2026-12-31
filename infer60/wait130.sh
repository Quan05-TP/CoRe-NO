#!/usr/bin/env bash
# Account for the final H118 development forecasts as soon as they finish.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
a=adapt130a
log=lanes130x118
root=test130a
if test "$1" = adapt;then
    for ((j=0;j<4800;j++));do
        if test "$(grep -hs '^end 118 ' "$log"/lane*.log|wc -l)" = 12;then break;fi
        if grep -qs '^Traceback' "$log"/lane*.log;then echo failed fitting;exit 2;fi
        sleep 4
    done
    test "$(find "$a" -name '*.pt'|wc -l)" = 432
    if ! test -s "$a/weights.json";then python -Bu -m infer60.train130 "$a" . seal;fi
    echo selection "$(sha256sum "$a/weights.json")"
    for ((j=0;j<2800;j++));do
        if test "$(find "$root" -name 'dev118_*.csv' |wc -l)" = 8;then break;fi
        sleep 4
    done
    mkdir -p pack130a
    python -Bu -m infer60.wrap130 pack130a .
elif test "$1" = trial;then
    i=$2
    for ((j=0;j<4800;j++));do
        if test -s "$a/weights.json";then break;fi
        sleep 4
    done
    test -s "$a/weights.json"
    if ! test -s "$root/dev118_$i.csv";then
        python -Bu -m infer60.dev130 "$root" . 118 "$i" 8
    fi
elif test "$1" = node;then
    test "$2" = 0 || test "$2" = 1
    if test "$2" = 0;then
        nohup flock -n "$root/select.lock" bash "$0" adapt >>"$root/select.log" 2>&1 </dev/null &
        echo select $!
    fi
    for k in {0..3};do
        i=$((4*$2+k))
        nohup flock -n "$root/extra$i.lock" bash "$0" trial "$i" >>"$root/extra$i.log" 2>&1 </dev/null &
        echo dev "$i" $!
    done
else exit 3
fi
