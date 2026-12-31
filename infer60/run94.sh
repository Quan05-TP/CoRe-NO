#!/bin/bash
# An independent development queue. Join each GPU only after its timed fit.
set -eu
node=$1
test "$node" = 0 || test "$node" = 1
root=profile94a
mkdir -p "$root"
run_one(){
   local gpu=$1
   local i=$((4*node+gpu))
   export CUDA_VISIBLE_DEVICES=$gpu
   if [ "${2:-}" = "follow" ];then
     for step in {1..2600};do
       if grep -qs "^end $i$" train91a/lane$i.log;then break;fi
       if grep -qs 'Error:' train91a/lane$i.log;then exit 1;fi
       sleep 5
     done
     grep -q "^end $i$" train91a/lane$i.log
   fi
   date -u
   if ! grep -qs "^end $i$" "$root/lane$i.log";then
     flock -n "$root/lane$i.lock" python -Bu -m infer60.profile94 "$root" . "$i" 8 cuda 2 >>"$root/lane$i.log" 2>&1
   fi
   grep -qs "^end $i$" "$root/lane$i.log"
   date -u
}
pids=()
for gpu in {0..3};do
    run_one "$gpu" "${2:-}" >>"$root/queue$((4*node+gpu)).log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid"||rc=1;done
exit "$rc"
