#!/usr/bin/env bash
# One matched decision fit per reader, slot and source clock.
# Submit separately on each node. Source validation must finish first.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
stage=$1
case "$stage" in 117|118|53) :;; *) exit 3;;esac
if test "$2" = node;then
    node=$3
    test "$node" = 0 || test "$node" = 1
    root=lanes130x$stage
    mkdir -p "$root" adapt130a
    for k in {0..5};do
        slot=$((6*node+k))
        file=$root/lane$slot
        nohup flock -n "$file.lock" bash "$0" "$stage" fit "$slot" >>"$file.log" 2>&1 </dev/null &
        echo "$stage" "$slot" $!
    done
else
    test "$2" = fit
    if test "$stage" != 53;then
        f=valid${stage}a
        for ((j=0;j<2600;j++));do
            if test "$(find "$f" -name 'score?.csv' | wc -l)" = 8;then break;fi
            if grep -qs '^Traceback ' "$f"/log/slot?.log;then exit 2;fi
            sleep 4
        done
        test "$(find "$f" -name 'score?.csv' | wc -l)" = 8
    fi
    python -Bu -m infer60.train130 adapt130a . "$stage" "$3" 12
fi
