#!/usr/bin/env bash
# Run from the shared experiment root, with archived H53 and H74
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
        # Run init and collect on node zero only. Download parts on both.
        op=${1:-parts}
        case "$op" in
            init|collect) if [[ $NODE == 0 ]];then py fetch76 "$op" .;fi ;;
            parts) py fetch76 "$NODE" . ;;
            *) exit 2 ;;
        esac
        ;;
    split)
        key=${1:?registered raw file manifest SHA-256}
        [[ $key =~ ^[a-f0-9]{64}$ ]]
        lanes store76 split76a gpu "$key"
        barrier split76a
        if [[ $NODE == 0 ]];then py store76 split76a collect . "$key";fi
        ;;
    field)
        lanes solve76 number76_1 gpu 1
        barrier number76_1
        if [[ $NODE == 0 ]];then py solve76 number76_1 collect . 1;fi
        ;;
    fit)
        for spec in "feature76 paths76a" "learn76 reader76a" "learn76 policy76a";do
            read -r mod stage <<<"$spec"
            lanes "$mod" "$stage" gpu
            barrier "$stage"
        done
        ;;
    pilot|dev)
        if [[ $job == dev ]]; then
            lanes develop76 develop76c gpu
            barrier develop76c
            if [[ $NODE == 0 ]];then py develop76 develop76c collect .;fi
        else
            lanes pilot76 pilot76a gpu
            barrier pilot76a
        fi
        ;;
    timing)
        lanes timing76 cost76e gpu
        barrier cost76e
        if [[ $NODE == 0 ]];then py timing76 cost76e collect .;fi
        ;;
    buy|read|score|stats)
        data=${1:?field, external or replay}
        case "$data" in field|external|replay) ;; *) exit 2;; esac
        key=${2:?registered input, purchase or forecast SHA-256}
        [[ $key =~ ^[a-f0-9]{64}$ ]]
        stage="${data}76$job"
        params=("$data" "$job" "$key")
        mod=transfer76
        if [[ $job == read ]];then
            lanes transfer76 "${data}76ref" cpu "$data" reference "$key" &
            pid=$!
        elif [[ $job == score ]];then mod=score76
        elif [[ $job == stats ]];then
            mod=stats76
            params=("$data" "$key")
        fi
        lanes "$mod" "$stage" gpu "${params[@]}"
        if [[ $job == read ]];then
            wait "$pid"
            barrier "${data}76ref"
        fi
        barrier "$stage"
        if [[ $NODE == 0 ]];then
            py "$mod" "$stage" collect . "${params[@]}"
            if [[ $job == stats ]];then py report76 . "$data" "$key";fi
        fi
        ;;
    *) echo 'fetch split field fit pilot dev timing buy read score stats'; exit 2 ;;
esac
