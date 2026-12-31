#!/bin/bash
# Each node runs this bounded foreground driver once under the cluster shell.
# Pass 0 or 1. All logs and checkpoints are on shared storage.
set -eu
node=$1
test "$node" = "0" || test "$node" = "1"
wait_for() {
 local path=$1
 local lim=$2
 for step in $(seq 1 "$lim");do
  if test -f "$path";then return 0;fi
  sleep 5
 done
 echo "missing $path"
 return 1
}
part() {
 local job=$1;shift
 if ! test -e "$job/lane$slot.log" || ! grep -qs "^end $slot$" "$job/lane$slot.log";then
    date -u
    flock -n "$job/lane$slot.lock" python -Bu -m "infer60.$1" "$job" "$slot" . "${@:2}" >>"$job/lane$slot.log" 2>&1
    grep -q "^end $slot$" "$job/lane$slot.log"
 fi
}
lane() {
 local gpu=$1 slot=$((4*node+$1))
 export CUDA_VISIBLE_DEVICES="$gpu"
 if [ "${2:-}" = "follow" ];then
    for step in {1..2100};do
        if grep -qs "^end $slot$" "valid81a/lane$slot.log";then break;fi
        if grep -qs "Error:" "valid81a/lane$slot.log";then exit 2;fi
        sleep 5
    done
    grep -q "^end $slot$" "valid81a/lane$slot.log"
 fi
 part pilot83a train83 quick
 part cross83a train83 build
 part train83a train83
 if [ "$slot" = 0 ];then
    for step in {1..3400};do
        if [ "$(grep -h '^end ' train83a/lane*.log|wc -l)" = 8 ];then break;fi
        if grep -qs 'Error:' train83a/lane*.log;then exit 2;fi
        sleep 5
    done
    test "$(grep -h '^end ' train83a/lane*.log|wc -l)" = 8
    if ! test -e selected83a/READY;then
       python -Bu -m infer60.choose83 selected83a . >selected83a/selection.log 2>&1
       grep '^locked ' selected83a/selection.log
       touch selected83a/READY
    fi
 fi
 wait_for selected83a/READY 3400
 read -r hash _ < <(sha256sum selected83a/weights.json)
 part valid83a review83 cuda selected83a "$hash"
 echo verified "$slot" "$hash"
}
mkdir -p pilot83a cross83a train83a selected83a valid83a
pids=()
for gpu in {0..3};do
 lane "$gpu" "${2:-}" >>"pilot83a/queue$((4*node+gpu)).log" 2>&1 &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
exit "$rc"
