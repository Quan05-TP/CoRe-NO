# Exterior-scale study

The [preannounced design](SCALE_TEST.md) names one method, two comparator
sets and two clustering rules. As a result of the **input** audit, the
clean five-panel criterion has already failed. Keep every example,
including repeated starting arrays. A descriptive sensitivity check below
is extra and cannot overwrite the design.

## Reproduction

Use the 34 + 8 frozen models in [the original run](RUN.md), the 14 in
[WITNESS](WITNESS_RUN.md) and the 8 in [CENTER](CENTER_RUN.md).
Set BLAS and OpenMP threads to one. Take the eight slots of the original
run as blocks in every subsequent comparison.

1. Generate the curator data via `python -m reach53.scale_data WORK/scale MODE`
   with MODE set to header, public, thermal and assemble. Retain the
   prior inventories under WORK for overlap checks. Restrict INPUT to
   the manifest and five files ending in Public.npz.
2. For each slot in 0 to 7 expose a single A800 and run
   `python -m reach53.scale_blind FIT fit SLOT PREVIOUS BASE`.
   Store stdout and stderr in FIT/laneSLOT.log. PREVIOUS contains
   the prior completed lane logs. This barrier avoids two training
   paths running simultaneously on the same accelerator.
3. Compute the six analytical methods on each panel with
   `python -m reach53.scale_blind BLIND classic PANEL INPUT`.
   Run `python -m reach53.scale_blind BLIND SLOT FIT INPUT BASE MORE WITNESS CENTER`
   using the same slots. Use seal in place of SLOT after all jobs have
   completed. Publish the resulting digest before moving any answers.
4. Transfer the five files ending in Answer.npz and five ending in
   Sources.json to ANSWERS. Score with
   `python -m reach53.scale_score RESULT BLIND FIT INPUT BASE MORE WITNESS CENTER ANSWERS SHA256`.
   All predictions, weights, synthetic sources and search records are
   checked again. The cost tables separate frozen readers and the
   incremental fitting expense.

## Input overlap and sensitivity

In the two added public validation sets, all 144 seven-frame blocks
are distinct within their respective panels. The 120 reaction records
have 100 distinct first-frame digests and the 24 active-matter records
have only four. Two starts are considered equal if the decoded first
scalar fields are byte-for-byte equal. This is a test of one variable.
It cannot establish identity of the remaining latent state.

Alongside the originally specified bootstrap over files and alternative
grouping by row on Reaction, also report sensitivity.csv. It uses all
the observations and groups both panels by the recorded hashes of their
initial scalar arrays (resampling seed 5497515). The other three panels
are unchanged. This analysis trades parameter grouping for grouping by
initial value. The four initial values in Active make precision estimates
particularly uncertain. No grouping removes all dependence. Absence of
an entry in earlier inventories is not proof of independence.
