#!/usr/bin/env bash
# Run from the shared experiment root, with archived H53, H74 and H76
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
    fetch)
        py fetch77 "$NODE" .
        ;;
    join)
        if [[ $NODE == 0 ]];then py fetch77 collect .;fi
        ;;
    split)
        key=${1:?registered source digest}
        [[ $key =~ ^[a-f0-9]{64}$ ]]
        lanes store77 store77a gpu "$key"
        barrier store77a
        if [[ $NODE == 0 ]];then py store77 store77a collect . "$key";fi
        ;;
    timing|check|screen|choose)
        case "$job" in
            timing) stage=cost77a;mod=timing77 ;;
            *) stage=${job}77a;mod=${job}77 ;;
        esac
        lanes "$mod" "$stage" gpu
        barrier "$stage"
        if [[ $NODE == 0 ]];then py "$mod" "$stage" collect .;fi
        ;;
    buy|read|score|stats)
        data=${1:?use field}
        case "$data" in field) ;; *) exit 2;; esac
        key=${2:?registered input, purchase or forecast SHA-256}
        [[ $key =~ ^[a-f0-9]{64}$ ]]
        stage="${data}77$job"
        params=("$data" "$job" "$key")
        mod=transfer77
        if [[ $job == read ]];then
            lanes transfer77 "${data}77ref" cpu "$data" reference "$key" &
            pid=$!
        elif [[ $job == score ]];then mod=score77
        elif [[ $job == stats ]];then
            mod=stats77
            params=("$data" "$key")
        fi
        lanes "$mod" "$stage" gpu "${params[@]}"
        if [[ $job == read ]];then
            wait "$pid"
            barrier "${data}77ref"
        fi
        barrier "$stage"
        if [[ $NODE == 0 ]];then
            py "$mod" "$stage" collect . "${params[@]}"
            if [[ $job == stats ]];then py report77 . "$data" "$key";fi
        fi
        ;;
    *) echo 'fetch join split screen choose check timing buy read score stats'; exit 2 ;;
esac
