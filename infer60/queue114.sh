#!/usr/bin/env bash
# Independently watch both source selections. Use only the twelve opened
# studies in this script. Persist all predictions on shared storage.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if test "$1" = node;then
  test "$2" = 0 || test "$2" = 1
  for m in 111 113; do
    mkdir -p valid${m}a/log
    for k in {0..3};do
      i=$((4*$2+k))
      f=valid${m}a/log/slot$i
      if test -e "$f.ok";then continue;fi
      nohup flock -n "$f.lock" bash "$0" slot "$m" "$i" >>"$f.log" 2>&1 </dev/null &
      echo "$m" "$i" $!
    done
  done
elif test "$1" = slot;then
  m=$2
  test "$m" = 111 || test "$m" = 113
  i=$3
  dst=valid${m}a
  log=train${m}a/log
  for ((j=0;j<5200;j++));do
    if test -e "$log/selected.ok";then break;fi
    if grep -qs '^Traceback ' "$log/select.log" "$log/slot$i.log";then exit 4;fi
    sleep 5
  done
  test -e "$log/selected.ok"
  model=selected${m}a
  key=$(sha256sum "$model/weights.json"|cut -d' ' -f1)
  python -Bu -m "infer60.review$m" "$dst" "$i" . cpu "$model" "$key"
  touch "$dst/log/slot$i.ok"
  if test "$i" = 0;then
    for ((j=0;j<1200;j++));do
      if test "$(find "$dst/log" -name 'slot*.ok'|wc -l)" = 8;then break;fi
      sleep 5
    done
    test "$(find "$dst/log" -name 'slot*.ok'|wc -l)" = 8
    mkdir -p pack${m}a
    python -Bu -m infer60.wrap81 "pack${m}a" . "$key" "$m" >"$dst/log/pack.log" 2>&1
    touch "$dst/log/pack.ok"
  fi
else exit 2
fi
