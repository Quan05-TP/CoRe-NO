# Paired exterior sensors on H2

This exploratory diagnostic reuses the scored H2 trajectories. It tests whether two depths of exterior sampling allow the same operators to recover more of the interior change. Eight sites lie immediately outside the blind region, seven have an outward partner two cells away. This trades angular coverage for depth. The test cannot isolate the causal effect of a normal derivative. The total remains 15 sites observed five times. Within each layout, every method receives identical readings and supervised splits. The two layouts contain different information.

Run from the repository root on the same source and target archives that produced H2. Export once. Each training process requires a different seed index and one visible GPU. On separate hosts use indices 0–3 and 4–7 with a shared directory. The example assumes one machine with eight visible GPUs.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m phase.paired export PAIRED --raw H2_raw
jobs=()
for slot in {0..7}; do
  CUDA_VISIBLE_DEVICES=$slot python -Bu -m phase.paired train PAIRED --slot "$slot" &
  jobs+=("$!")
done
python -Bu -m phase.paired analytic PAIRED
for job in "${jobs[@]}"; do wait "$job"; done
python -Bu -m phase.paired score PAIRED --raw H2_raw
python -Bu -m phase.audit_arrays H2_raw PAIRED/output
python -Bu -m phase.layout H2_raw SHARED/H2 PAIRED
```

Use a fresh directory and a new process at each stage so that sensor-dependent linear maps and weights cannot carry over. The last stage compares raw-unit errors on matching trajectories and seeds, checks hashes and saves both coordinate lists. Each fit uses the H2 eight-second CUDA update cap. The [matched layout report](results/paired/layout.csv) uses the same model as its own control. Positive gains favor the paired layout. The [neural report](results/paired/output/neural.csv) compares the methods within that layout.
