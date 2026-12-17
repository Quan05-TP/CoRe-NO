#!/usr/bin/env bash
# Launch once per GPU with SLOT=0..7, one visible device each. Linux only.
# DATA, NEXTOP_CENTER_ROOT and OUT must be identical across hosts.
set -euo pipefail
: "${DATA:?compiled Atlas root}" "${OUT:?fresh shared output directory}"
: "${NEXTOP_CENTER_ROOT:?dense center root}" "${SLOT:?unique slot 0..7}"
[[ $SLOT =~ ^[0-7]$ ]] || exit 2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$OUT"
mkdir "$OUT/started-$SLOT"
run_nextop_module() { python -B -u -m "nextop.$1" "${@:2}"; }
wait_file() {
    local end=$((SECONDS+14400))
    until [[ -f "$1" ]]; do
        if ((SECONDS>end)); then echo "Timed out waiting for $1" >&2; return 1; fi
        sleep 3
    done
}
phase() { run_nextop_module queue --root "$DATA" --slot "$SLOT" --out "$OUT/run$1" --save-weights "${@:2}"; }
phase 1
phase 2 --arms Propagate CNO TNP MIMONet LearnedCondensation
phase 3 --tasks PO EL Coated Pulse --arms ModeOnly NoTrend JointModes Conditional
phase 4 --tasks HX LDC --arms MeshLinear MeshDual NoMesh
run_nextop_module extension_queue --slot "$SLOT" --root "$DATA" --out "$OUT/extension"
tasks=(HX LDC EL PO CY AR)
runs=("$OUT"/run{1..4})
sources=(. . . .)
if [[ "$SLOT" == 0 ]]; then
    for dir in "${runs[@]}" "$OUT/extension"; do wait_file "$dir/complete.json"; done
    run_nextop_module holdout seal --runs "${runs[@]:0:3}" --sources . . . \
        --primary Propagate --count 256 --seeds 13 29 47 --out "$OUT/seal.json" \
        --arms Propagate JointModes NoTrend ModeOnly Conditional Response Base Kernel FNO GINO GlobalGaussian DeepONet Transolver CNO MIMONet TNP LearnedCondensation Free InSample Direct
    for t in "${tasks[@]}"; do runs+=("$OUT/extension/$t"); sources+=(.); done
    run_nextop_module public_replay seal --runs "${runs[@]}" --sources "${sources[@]}" --out "$OUT/publicseal.json"
    (cd "$OUT"; sha256sum seal.json publicseal.json > hashes.part; mv hashes.part hashes)
fi
wait_file "$OUT/hashes"
(cd "$OUT"; sha256sum -c hashes)
psha=$(awk '$2=="publicseal.json" {print $1}' "$OUT/hashes")
ssha=$(awk '$2=="seal.json" {print $1}' "$OUT/hashes")
public_args=(--seal "$OUT/publicseal.json" --sha256 "$psha")
synthetic_args=(--seal "$OUT/seal.json" --sha256 "$ssha")
if (( SLOT < 6 )); then
    run_nextop_module public_replay forecast "${public_args[@]}" --root "$DATA" --task "${tasks[SLOT]}" --out "$OUT/pred"
elif (( SLOT == 6 )); then
    run_nextop_module physics_audit predict "${synthetic_args[@]}" --out "$OUT/physics_pred" > "$OUT/coarse.part"
    mv "$OUT/coarse.part" "$OUT/coarse.digest"
else
    wait_file "$OUT/coarse.digest"
    run_nextop_module holdout score "${synthetic_args[@]}" --out "$OUT/test"
    run_nextop_module physics_audit score --pred "$OUT/physics_pred" --sha256 "$(tail -1 "$OUT/coarse.digest")" \
        --test "$OUT/test" --out "$OUT/physics.json"
fi
if [[ "$SLOT" == 0 ]]; then
    for t in "${tasks[@]}"; do wait_file "$OUT/pred/$t/predictions.json"; done
    run_nextop_module public_replay commit "${public_args[@]}" --pred "$OUT/pred" --out "$OUT/manifest.json" > "$OUT/manifest.digest"
    args=("${public_args[@]}" --pred "$OUT/pred" --root "$DATA" --manifest "$OUT/manifest.json" --digest "$(tail -1 "$OUT/manifest.digest")")
    run_nextop_module public_replay score "${args[@]}" --out "$OUT/public"
    run_nextop_module compare_public --public "$OUT/public" --runs "$OUT"/run{1..4} "$OUT/extension" --out "$OUT/public_review"
    run_nextop_module differences "${args[@]}" --public "$OUT/public" --complete-sha256 "$(sha256sum "$OUT/public/complete.json"|cut -c1-64)" --out "$OUT/differences.json"
    wait_file "$OUT/physics.json"
    run_nextop_module audit --run "$OUT/test" --primary Propagate --tasks Coated Pulse --split test --seeds 13 29 47 \
        --controls JointModes NoTrend ModeOnly Conditional Response Base Kernel FNO GINO GlobalGaussian DeepONet Transolver CNO MIMONet TNP LearnedCondensation Free InSample Direct \
        --out "$OUT/synthetic_review"
fi
