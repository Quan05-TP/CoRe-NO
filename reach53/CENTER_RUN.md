# Running the mean separation experiment

Use the source stores and locked networks from the [original study](RUN.md)
and [external innovation experiment](WITNESS_RUN.md). Consult [the design](CENTER_TEST.md)
for the estimands. The same CUDA graph comparison and data stream
are used in both studies. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and
MKL_NUM_THREADS to 1.

1. Curator runs `python -m reach53.center_data WORK/center MODE`, for
   header, public, thermal and assemble in that order. Here WORK is the
   history folder including the manifests of the earlier studies, e.g.
   WORK/fork/panels. Pass only *Public.npz and manifest.json into INPUT.
2. One process per device, SLOT 0..7 with each process seeing one GPU.
   PREVIOUS holds the lane logs from the previous completed study. Use
   `python -m reach53.center_fit FIT SLOT PREVIOUS BASE` and save each
   stdout/stderr to FIT/laneSLOT.log. Replace SLOT with a number. BASE,
   MORE, WITNESS are the 34, 8 and 14 previously frozen model folders.
   H53 banks live in BASE/banks.
3. For every panel use `python -m reach53.center_blind BLIND classic PANEL INPUT`
   without a GPU. For the same eight slots run
   `python -m reach53.center_blind BLIND SLOT FIT INPUT BASE MORE WITNESS`.
   After all logs show completion, run
   `python -m reach53.center_blind BLIND seal FIT INPUT BASE MORE WITNESS`.
   Store the returned SHA-256 publicly. Do not share the answer folder with
   the prediction job.
4. Transfer only *Answer.npz into ANSWERS for scoring. Use
   `python -m reach53.center_score RESULT BLIND FIT INPUT BASE MORE WITNESS ANSWERS SHA256`.
   The analysis verifies a second complete seal before reading the answers.
   Expect six panel aggregates, decisions, individual scores, costs and
   paired contrasts. Costs tagged historical use previously trained weights.

## Input checks

The 308 records produce 5,156 windows. The 100 pressure and 160 smoke
starts are distinct and showed no exact matches in the available
inventories of 2,627 and 1,416 starts respectively. All archived clips
within each of those panels are unique. The 48 new thermal simulations
have distinct field digests. Peak CFL was below 0.293, maximum wall
error below 2.2 × 10⁻¹⁶ and maximum tail fraction below 0.00019.
Peak RMS discrepancies for the 96 versus 192 check relative to the
finer increments were below 0.00000413 (case 2) and 0.00630 (case 42).
These checks cannot exclude finer scale numerical errors elsewhere.
