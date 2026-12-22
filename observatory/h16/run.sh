#!/usr/bin/env bash
# One process for each of eight GPUs. Each process sees one device at local index 0.
# Reuses the blind common archive and development panels from H15.
set -euo pipefail
root=${1:?run directory}
old=${2:?historical development root}
slot=${3:?global slot}
start=${4:-all}
[[ $slot =~ ^[0-7]$ ]] && [[ $start =~ ^(all|mechanism|fit|inference)$ ]] || exit 2
[[ ! -e "$root/seal.json" && ! -e "$root/answers" && ! -e "$root/labels" ]] || exit 3
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$root/logs"
module() { local m=$1; shift; python -Bu -m "observatory.h16.$m" "$@"; }
barrier() {
    local job=$1 file=$2 folder=$3 pattern=$4 n=$5 waited=0
    while [[ ! -f "$root/$file" ]]; do
        if [[ -d "$root/$folder" && $(find "$root/$folder" -type f -name "$pattern" | wc -l) -eq $n ]]; then
            (
             flock -w 300 6
             if [[ ! -f "$root/$file" ]]; then module "$job" "$root"; fi
            ) 6>"$root/logs/$job.lock"
            break
        fi
        sleep 2
        (( waited+=2 ))
        if (( waited>2400 )); then echo "Timeout waiting for $file" >&2; return 4; fi
    done
    test -s "$root/$file"
}
if [[ $start == all ]]; then
    module heated "$root" "$slot"
    module scatter "$root" "$slot"
    module development "$root" "$old" "$slot" original
fi
if [[ $start == all || $start == mechanism ]]; then
    barrier supply supply.json scatter 's??.????.npz' 384
    module development "$root" "$old" "$slot" mechanism
fi
if [[ $start != inference ]]; then
    module registered "$root" "$slot" policy
    barrier nominate nomination.json mechanism '*.json' 136
    module registered "$root" "$slot" main strict reference
fi
test -s "$root/nomination.json"
module predict "$root" "$slot" policy main strict reference classical
echo "H16 COMPLETE $slot"
