#!/usr/bin/env bash
# Queue the source fits behind the paired moment fits on
# each individual device. Pass "now" instead of "after" on a fresh run.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
job=train117a
log=$job/log
mkdir -p "$log"
if test "$1" = slot;then
  i=$2
  if test "$3" = after;then
    for ((j=0;j<5000;j++));do
      if test -e train113a/log/fit$i.ok;then break;fi
      if grep -qs '^Traceback ' train113a/log/slot$i.log;then exit 4;fi
      sleep 4
    done
    test -e train113a/log/fit$i.ok || exit 3
  else test "$3" = now
  fi
  for ((j=0;j<2500;j++));do
    if test -e proxy116a/$i/field.json;then break;fi
    sleep 4
  done
  test -e proxy116a/$i/field.json
  export CUDA_VISIBLE_DEVICES=$((i%4))
  printf 'starting %s %s\n' "$i" "$(date -u)"
  # Exercise the complete graph before starting the timed paths.
  mkdir -p quick117a
  python -Bu -m infer60.train117 quick117a "$i" . quick >"$log/graph$i.log" 2>&1
  python -Bu -m infer60.train117 "$job" "$i" .
  touch "$log/fit$i.ok"
elif test "$1" = select;then
  export CUDA_VISIBLE_DEVICES=""
  for ((j=0;j<5000;j++));do
    if test "$(find "$log" -name 'fit*.ok'|wc -l)" = 8;then break;fi
    sleep 5
  done
  test "$(find "$log" -name 'fit*.ok'|wc -l)" = 8
  mkdir -p selected117a
  python -Bu -m infer60.choose117 selected117a .
  touch "$log/selected.ok"
elif test "$1" = node;then
  test "$2" = 0 || test "$2" = 1
  for k in {0..3};do
    id=$((4*$2+k))
    test ! -f "$log/fit$id.ok" || continue
    f=$log/slot$id
    nohup flock -n "$f.lock" bash "$0" slot "$id" "$3" >>"$f.log" 2>&1 </dev/null &
    echo slot "$id" $!
  done
  if test "$2" = 0 && test ! -f "$log/selected.ok";then
    nohup flock -n "$log/select.lock" bash "$0" select >>"$log/select.log" 2>&1 </dev/null &
    echo selection $!
  fi
else exit 2
fi
