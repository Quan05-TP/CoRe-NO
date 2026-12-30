#!/usr/bin/env bash
# Run from the shared experiment root, with archived H53, H74, H76 and H78
# inputs, H69B proof records and weights. Use shared storage on A800. Set PYTHONPATH to this repo and the H53 parents.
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
    generate)
        lanes solve79 number79b gpu 1
        barrier number79b
        if [[ $NODE == 0 ]];then py solve79 number79b collect . 1;fi
        ;;
    timing|check|audit)
        case "$job" in
            timing) stage=cost79a;mod=timing79 ;;
            *) stage=${job}79a;mod=${job}79 ;;
        esac
        lanes "$mod" "$stage" gpu
        barrier "$stage"
        if [[ $NODE == 0 ]];then py "$mod" "$stage" collect .;fi
        ;;
    stratify)
        key=${1:?registered forecast SHA-256}
        [[ $key =~ ^[a-f0-9]{64}$ ]]
        lanes strata79 strata79a gpu "$key"
        barrier strata79a
        if [[ $NODE == 0 ]];then py strata79 strata79a collect . "$key";fi
        ;;
    buy|read|score|stats)
        data=${1:?use field}
        case "$data" in field) ;; *) exit 2;; esac
        key=${2:?registered input, purchase or forecast SHA-256}
        [[ $key =~ ^[a-f0-9]{64}$ ]]
        stage="${data}79$job"
        params=("$data" "$job" "$key")
        mod=transfer79
        if [[ $job == read ]];then
            lanes transfer79 "${data}79ref" cpu "$data" reference "$key" &
            pid=$!
        elif [[ $job == score ]];then mod=score79
        elif [[ $job == stats ]];then
            mod=stats79
            params=("$data" "$key")
        fi
        lanes "$mod" "$stage" gpu "${params[@]}"
        if [[ $job == read ]];then
            wait "$pid"
            barrier "${data}79ref"
        fi
        barrier "$stage"
        if [[ $NODE == 0 ]];then
            py "$mod" "$stage" collect . "${params[@]}"
            if [[ $job == stats ]];then py report79 . "$data" "$key";fi
        fi
        ;;
    *) echo 'generate check audit timing buy read score stats stratify'; exit 2 ;;
esac
