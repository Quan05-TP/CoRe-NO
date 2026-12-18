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

## Observed effects

The [paired layout](results/paired/layout.json) raised Phase field RMSE by 16.71%, 0.73% and 4.41% in CFD, acoustics and RB. Its increment RMSE rose 9.65% and 1.76% in CFD and RB, and fell 0.88% in acoustics. The CFD [increment cosine](results/paired/output/motion.csv) fell from 0.256 to 0.069. Across families, Phase field and change RMSE rose 7.28% and 3.51%. Spectrum errors rose 2.20% and 1.04%. Within the paired layout neither method stably beat the strongest controls on both endpoints in any family.

All [168 fitted weight hashes and update budgets](results/paired/compute.csv) were checked. The array audit verified 696 paired prediction records including 234 unique task and file hash combinations. The transfer bundle SHA-256 was `dde2e55d110ac8d1501de2b49072529abfa30a4cd8b2cfedba09178eb8ace0f9`.
