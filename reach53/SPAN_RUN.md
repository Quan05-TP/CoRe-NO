# Reproducing the time decision study

The [selection rule](SPAN_TEST.md) was committed in 75513f7 before the
first run of the field extractor. [Sources and hypotheses](SPAN.md) and
[training](span_fit.py) are separate from the main spatial task. The first
version of the prose counted only one of the two selector data generators.
The code has always used both. The manifest digest over public and
intervention inputs and the withheld answer hashes is
`cbe8a9203dda4d3d3734014e14a80f60ba6b73f5990c703366f01d3905cf0379`.

|Set|Records|Physical units|Windows|History check|
|---|---:|---:|---:|---|
|Jump|100|100|4,800|100 distinct initial frames, 0 earlier matches|
|Smoke|152|19|4,560|152 distinct initial frames, 0 earlier matches|
|Shear|48|28|2,304|48 distinct blocks, 0 exact matches in the earlier 64|
|Thermal|70|35|2,520|4 distinct starts, 70 distinct blocks, reused archive|

The first two checks use the historical records enumerated by [overlap](overlap.py)
and the main H53 reservation. The checks cover exact matches only.
All choices, runs and outputs are tagged by zero-based slot.

1. Run `python -m reach53.span_data WORK/h53/time header`, then use
   `pull` and `assemble` in place of `header`. Assembly requires the
   historical proofs in WORK. Copy only *Public.npz, *Options.npz,
   *Sources.json and manifest.json into DATA. Supply no *Answer.npz.
2. Fit with `span_fit.run(Path(TRAIN), slot, None, Path(OLD))` on one
   visible A800 per process for each slot 0 through 7. OLD is the
   development archive from [DIRECTION](DIRECTION.md). The command-line
   interface instead takes an upstream job directory as its third argument
   and waits for that lane. Training emits separate reader and selector
   snapshots, draw hashes and old-cohort summaries.
3. For each slot run `python -m reach53.span_blind BLIND SLOT TRAIN DATA`
   with one GPU. The process waits for the training log in TRAIN/laneSLOT.log.
   All eight order manifests must be committed before any process reads
   additional values. Verification replays the paid call for the primary
   selector and requires agreement with the selected entry in the action table.
4. Run `python -m reach53.span_blind BLIND seal TRAIN DATA` once.
   Publish the SHA-256 of BLIND/sealed.json. Then and only then transfer
   the four answer files to ANSWERS. Score using
   `python -m reach53.span_score REPORT BLIND DATA TRAIN ANSWERS SHA256`.
   Use fresh output paths. No files are overwritten.
5. Timing measures the median of three full passes after warm-up at
   batch 256. The primary reader and selector each require one pass.
   Report selector generation and training costs separately. Bootstrap draws
   use seeds 534992 through 534995 in table order. The primary contrast
   averages all training seeds and resamples physical units. Seed-to-seed
   variation is reported separately. The two clocks share checkpoints
   from each optimization path.
