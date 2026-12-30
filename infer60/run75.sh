#!/usr/bin/env bash
# Run from the shared experiment root, with archived H53 and H74
# inputs and weights. Set PYTHONPATH to this repo and the H53 parents.
# Each phase can be re-entered using only identical checkpoint files.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${NODE:?use NODE=0 or NODE=1}"
[[ "$NODE" == 0 || "$NODE" == 1 ]]
job=${1:?provide a stage}
shift
home=.
py(){ python -Bu -m "infer60.$1" "${@:2}"; }
lanes(){
    local mod=$1 stage=$2 device=$3
    shift 3
    local ids=() rc=0
    mkdir -p "$stage"
    for gpu in {0..3}; do
        local n=$((4*NODE+gpu))
        local f="$stage/lane$n.log"
        if grep -qs "^end $n$" "$f";then continue;fi
        if [[ -e "$f" ]];then
            printf 'Inspect the incomplete log %s before retrying\n' "$f" >&2
            return 1
        fi
        local visible=$gpu
        if [[ "$device" == cpu ]]; then visible="";fi
        CUDA_VISIBLE_DEVICES="$visible" flock -n "$stage/lane$n.lock" \
            python -Bu -m "infer60.$mod" "$stage" "$n" "$home" "$@" >"$f" 2>&1 &
        ids+=("$!")
    done
    for pid in "${ids[@]}";do wait "$pid" || rc=1;done
    return "$rc"
}
barrier(){
    local name=$1
    local until_time=$((SECONDS+21600))
    for n in {0..7};do
        local f="$name/lane$n.log"
        until grep -qs "^end $n$" "$f";do
            if grep -qs '^Traceback' "$f" || ((SECONDS > until_time));then
                printf 'Inspect %s\n' "$f" >&2
                return 1
            fi
            sleep 4
        done
    done
}
case "$job" in
    smoke)
        lanes test75 test75b gpu
        barrier test75b
        ;;
    field)
        count=${1:-4}
        [[ "$count" == 4 || "$count" == 8 || "$count" == 16 || "$count" == 32 ]]
        lanes solve75 "number75_$count" gpu "$count"
        barrier "number75_$count"
        if [[ $NODE == 0 ]];then py solve75 "number75_$count" collect . "$count";fi
        ;;
    timing)
        lanes timing75 cost75a gpu
        barrier cost75a
        if [[ $NODE == 0 ]];then py timing75 cost75a collect .;fi
        ;;
    buy|read|score|stats)
        data=${1:?field}
        case "$data" in field) ;; *) exit 2;; esac
        key=${2:?registered input, purchase or forecast SHA-256}
        [[ $key =~ ^[a-f0-9]{64}$ ]]
        stage="${data}75$job"
        params=("$data" "$job" "$key")
        mod=transfer75
        if [[ $job == read ]];then
            lanes transfer75 "${data}75ref" cpu "$data" reference "$key" &
            pid=$!
        elif [[ $job == score ]];then mod=score75
        elif [[ $job == stats ]];then
            mod=stats75
            params=("$data" "$key")
        fi
        lanes "$mod" "$stage" gpu "${params[@]}"
        if [[ $job == read ]];then
            wait "$pid"
            barrier "${data}75ref"
        fi
        barrier "$stage"
        if [[ $NODE == 0 ]];then
            py "$mod" "$stage" collect . "${params[@]}"
            if [[ $job == stats ]];then py report75 . "$data" "$key";fi
        fi
        ;;
    *) echo 'smoke field buy read score stats timing'; exit 2 ;;
esac
