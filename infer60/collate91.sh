#!/bin/bash
set -eu
ver=$1
if [ "$ver" != 83 ] && [ "$ver" != 91 ];then exit 3;fi
for i in {1..4400};do
    if [ "$(grep -sh '^end ' valid"$ver"a/lane*.log |wc -l)" = 8 ];then break;fi
    if grep -qs 'Error:' valid"$ver"a/lane*.log;then exit 2;fi
    sleep 5
done
test "$(grep -sh '^end ' valid"$ver"a/lane*.log |wc -l)" = 8
read -r key _ < <(sha256sum selected"$ver"a/weights.json)
python -Bu -m infer60.wrap81 pack"$ver"a . "$key" "$ver"
