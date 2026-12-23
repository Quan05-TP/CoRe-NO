#!/usr/bin/env bash
# One visible GPU per slot, six repacked and six independently generated archives.
set -euo pipefail
root=${1:?work root}
old=${2:?previous numerical panels}
slot=${3:?one of 0 through 7}
start=${4:-all}
[[ $slot =~ ^[0-7]$ ]] && [[ $start =~ ^(all|mechanism|fit|inference)$ ]] || exit 2
[[ ! -e "$root/seal.json" && ! -e "$root/answers" && ! -e "$root/labels" && ! -e "$root/reference" ]] || exit 3
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$root/logs"
module() { local m=$1; shift; python -Bu -m "observatory.h19.$m" "$@"; }
barrier() {
    local job=$1 file=$2 folder=$3 pattern=$4 n=$5 waited=0
    while [[ ! -s "$root/$file" ]]; do
        if [[ $slot == 0 && -d "$root/$folder" && $(python -B -c 'import pathlib,sys;print(len(list(pathlib.Path(sys.argv[1]).glob(sys.argv[2]))))' "$root/$folder" "$pattern") -eq $n ]]; then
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
    module wave "$root" "$slot" strata
    module plates "$root" "$slot"
    module wave "$root" "$slot" bumps
    module plumes "$root" "$slot"
    module labyrinth "$root" "$slot"
    module closed "$root" "$slot"
fi
if [[ $start == all || $start == mechanism ]]; then
    barrier stock supply.json closed 's??.????.npz' 256
    module development "$root" "$old" "$slot"
fi
if [[ $start != inference ]]; then
    module registered "$root" "$old" "$slot" policy
    dev_total=$(python -B -c 'from observatory.h19.nominate import selection;print(len(selection()))')
    barrier nominate nomination.json mechanism '*.json' "$dev_total"
    module registered "$root" "$old" "$slot" main
    module predict "$root" "$old" "$slot" policy main
    module registered "$root" "$old" "$slot" strict
    module predict "$root" "$old" "$slot" strict
    module registered "$root" "$old" "$slot" reference
fi
test -s "$root/nomination.json"
module predict "$root" "$old" "$slot" policy main strict reference classical
echo "H19 COMPLETE $slot"
