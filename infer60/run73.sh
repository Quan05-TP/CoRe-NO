#!/usr/bin/env bash
# Run from the shared experiment root, with archived H53/H69/H70/H72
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
    tests)
        py test_transfer73
        py test_score73
        py test_stats73
        ;;
    records)
        : "${LIBARCHIVE:?absolute path to a verified RAR5 capable libarchive}"
        if [[ $NODE == 0 ]];then
            py fetch73 . chirp.mat
            py measure73 . Guided
            src=10um
        else
            src=5um
        fi
        py fetch73 . "$src-DATA.rar"
        py unpack73 . "$src" "$LIBARCHIVE"
        py measure73 . "$src"
        ;;
    train)
        lanes build73 experiments73a gpu
        lanes gain73 signed73a gpu
        lanes gain73 choice73a gpu
        ;;
    dev|smoke|timing|screen)
        case "$job" in
            dev) mod=develop73; name=develop73a ;;
            smoke) mod=smoke73; name=verify73b ;;
            timing) mod=timing73; name=cost73a ;;
            screen) mod=validity73; name=validity73a ;;
        esac
        lanes "$mod" "$name" gpu
        barrier "$name"
        if [[ $NODE == 0 ]];then py "$mod" "$name" collect .;fi
        ;;
    buy|read|reduce)
        src=${1:?Guided, 10um or 5um}
        case "$src" in Guided|10um|5um) ;; *) exit 2;; esac
        key=${2:?registered input, purchase or forecast SHA-256}
        [[ $key =~ ^[a-f0-9]{64}$ ]]
        tag="${src,,}73"
        if [[ $job == reduce ]];then
            lanes score73 "${tag}reduce" gpu "$src" reduce "$key"
            lanes score73 "${tag}audit" cpu "$src" audit "$key"
            barrier "${tag}audit"
        else
            aux=support
            if [[ $job == read ]];then aux=reference;fi
            lanes transfer73 "$tag$aux" cpu "$src" "$aux" "$key" &
            pid=$!
            lanes transfer73 "$tag$job" gpu "$src" "$job" "$key"
            wait "$pid"
            barrier "$tag$job"
            barrier "$tag$aux"
            if [[ $NODE == 0 ]];then py transfer73 "$tag$job" collect . "$src" "$job" "$key";fi
        fi
        ;;
    stats)
        [[ $# == 3 ]]
        for src in guided 10um 5um;do barrier "${src}73audit";done
        lanes stats73 summary73a gpu "$@"
        barrier summary73a
        if [[ $NODE == 0 ]];then py report73 . "$@";fi
        ;;
    *) printf '%s\n' 'Supported stages are tests, records, train, dev, smoke, screen, timing, buy, read, reduce and stats' >&2;exit 2;;
esac
