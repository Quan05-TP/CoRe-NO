# Replicating the outage test

[Reservation](CUT_TEST.md) · [Construction](cut_data.py) · [Public packet](cut_plan.py)
· [Fitting](cut_fit.py) · [Seal](cut_blind.py) · [Statistics](cut_score.py)

The manifest SHA-256 for this run is
`5be8320d458f3e5a3d25f3e48ac31ccb085efd41c4669f34d90d389faae7839d`.
All indices below are zero based. Run modules from the repository root.
Use the environment, pipeline stages, CPU thread limits, common synthetic
banks and final clean-model checkpoints described in [RUN](RUN.md).
`ORIGINAL` and `MORE` are the base and extra clean-model fit folders.
Paths in uppercase stand for directories. Use initially empty outputs.

|Panel|Records|Clusters|Windows|Resampling unit|
|---|---:|---:|---:|---|
|Wave|100|100|900|Trajectory|
|Rolls|48|24|3,456|Parameter pair|
|Plume|152|19|760|Forcing|
|Gas|160|16|4,320|Row, same across gases|
|Thermal|70|35|420|Parameter file, diagnostic only|

1. Run `python -m reach53.cut_data WORK/h53/cut header`, then the same
   command with `public`, `thermal` and `assemble`. Assembly requires
   the earlier [overlap records](overlap.py) and the original H53, time
   and joint source manifests. File names and ranges are set before
   retrieval. Copy only the five Public files and manifest to INPUT.
   Retain Answer files separately. Include full-precision timestamps.
2. Run one worker per GPU with isolated CUDA visibility, global slots
   0 through 7. Each lane first waits for the previous study's
   corresponding completion line in PREVIOUS/laneSLOT.log.

   ```sh
   python -Bu -m reach53.cut_fit FIT SLOT PREVIOUS ORIGINAL > FIT/laneSLOT.log
   python -Bu -m reach53.cut_blind BLIND SLOT FIT INPUT ORIGINAL MORE
   ```

   The first command includes 156 search fits distributed across
   the eight slots, and 26 final fits per slot. The second makes all
   frozen forecasts. Six clean-training diagnostic readers are replayed
   with the same masks. Each has its own original rate search.
3. On CPU run one process per panel using
   `python -Bu -m reach53.cut_blind BLIND classic PANEL INPUT`. Run
   `python -Bu -m reach53.cut_blind BLIND seal FIT INPUT ORIGINAL MORE`
   once after all predictions. Publish the SHA of BLIND/sealed.json.
4. Only now release the five Answer files to ANSWERS and run on CPU
   `python -Bu -m reach53.cut_score OUT BLIND FIT INPUT ORIGINAL MORE ANSWERS SHA`.
   Keep the NPZ tables as the per-seed, per-unit sufficient statistics.
   To reconstruct contrasts run `analysis(Path("OUT"))` from cut_score.
   Tests run with `python -m unittest reach53.test_cut reach53.test_stencil`.

## Checks before prediction

No matching initial snapshot appeared for Wave against 2,227 available
prior pressure digests, Plume against 1,112 smoke digests, or Gas against
240 earlier density digests. All within-panel starts were distinct for
these three archives. Thermal had only eight initial hashes across its
70 records and 70 distinct later blocks. Multiple parameter files share
initial profiles. Do not promote its conditional intervals to independent
system evidence. These checks cannot exclude every possible dependence.

Rolls used 24 new coefficient pairs and new perturbations. The maximum
monitored CFL was 0.291, wall error below 2.3 × 10⁻¹⁶, tail fraction
below 0.000171. The maximum ratio between RMS discrepancy under doubled
resolution and the fine-grid signed increment was 0.00000353 for case
2 and 0.01507 for case 42, rounded up. This is a numerical check on
two trajectories. It does not verify all cases or small method differences.
