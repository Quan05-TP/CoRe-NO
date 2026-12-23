#!/usr/bin/env bash
# One visible GPU per slot, common read-only input tree for the first eight archives.
set -euo pipefail
root=${1:?work root}
old=${2:?previous numerical panels}
slot=${3:?one of 0 through 7}
start=${4:-all}
[[ $slot =~ ^[0-7]$ ]] && [[ $start =~ ^(all|mechanism|fit|inference)$ ]] || exit 2
[[ ! -e "$root/seal.json" && ! -e "$root/answers" && ! -e "$root/labels" && ! -e "$root/reference" ]] || exit 3
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$root/logs"
module() { local m=$1; shift; python -Bu -m "observatory.h17.$m" "$@"; }
barrier() {
    local job=$1 file=$2 folder=$3 pattern=$4 n=$5 waited=0
    while [[ ! -s "$root/$file" ]]; do
        if [[ -d "$root/$folder" && $(find "$root/$folder" -type f -name "$pattern" | wc -l) -eq $n ]]; then
            (
                flock -w 900 6
                if [[ ! -s "$root/$file" ]]; then module "$job" "$root" "$old"; fi
            ) 6>"$root/logs/$job.lock"
            break
        fi
        sleep 2
        (( waited+=2 ))
        if (( waited>6000 )); then echo "Timeout waiting for $file" >&2; return 4; fi
    done
    test -s "$root/$file"
}
if [[ $start == all ]]; then
    module cavity "$root" "$slot"
    module corridor "$root" "$slot"
fi
if [[ $start == all || $start == mechanism ]]; then
    barrier stock supply.json corridor 's??.????.npz' 512
    module development "$root" "$old" "$slot"
fi
if [[ $start != inference ]]; then
    module registered "$root" "$old" "$slot" policy
    barrier nominate nomination.json mechanism '*.json' 112
    module registered "$root" "$old" "$slot" main strict reference
fi
test -s "$root/nomination.json"
module predict "$root" "$old" "$slot" policy main strict reference classical
echo "H17 COMPLETE $slot"
