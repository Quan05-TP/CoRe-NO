# H38 independent evaluator and diagnostics

[Decision](DECISION.md) · [sealed inputs](CUSTODY.md) ·
[temperature](NUMERICS.md) · [forecast checks](receipt.py) ·
[reader](evaluate.py) · [summary](report.py)

## Handoff

The prediction runtime and the evaluation runtime have independent
manifests. Generate the former with `package.build` and the latter
with `courier.build`. Only the former is given to training jobs.
The scorer uses NumPy without model imports. The exterior release
and ten local references were generated after
[45abf41](https://github.com/Quan05-TP/CoRe-NO/commit/45abf41).

|Object|SHA-256|
|---|---|
|Permuted input NPY|96a9312346b8bc2e6319b0fa9ab2c88c36025f8963033038201d91441af12ba0|
|Local reference manifest|aed611554053b9201cd39d3fda75c850a2bc81b78c858e86eec073e142115567|
|Scoring manifest|a16f71e488261873cb852106b40178ad8146793ced8748afdeca080336589eba|
|Scoring ZIP|a1e5cfc271b165e7722c054125ed6ef5af4cd36ce70cde338de831059067e8b3|

On the scorer host, after all eight completion records, use
`receipt.write(home, code, readings, destination)`. Check the 61
source receipts, network and calibration data digests, 384 fit
histories, hardware IDs, seeds and two budgets. Check each forecast's
shape, precision, fields, maxima, hash, identity and reconstruction
of the deployed scalar and four-band decisions. Send the receipt
to the curator and compare to its external hash. Combine with the
local forecasts using `curation.approve`. Publish both commitment
files before using the 138 outcome records.

Use `curation.metadata((study35, held38))` for the canonical string
array. Save it as labels.npy. The evaluation packet builder
`courier.targets` validates each inventory, the complete forecast
commitment, permutations, shapes, digests and IDs. It sends an
evaluation copy of the CPU forecasts, labels, truth, permutation
and receipts to storage. The function `evaluate.run` verifies each
prediction again and reconstructs all 14,605 vectors per case.
The result contains sufficient statistics and a digest manifest.
No case-level prediction or raw measurement enters Git.

## Comparisons

* Compute all risks in contiguous float64 after inversion of the
  exterior permutation. Zero change ties with zero change. Always
  retain negative skill. When a denominator is zero store an
  undefined ratio. No confidence bound is declared if it is
  undefined in any paired draw. No inference treats the alternative
  clocks as independent replicas.
* Use the 73 cluster cells for risk comparison and 124 overlapping
  strata for descriptive results. Keep the 12 temperature suffixes
  aligned across the three Ra. Draw whole-room multiplicities
  independently. Use the same multinomial seed multiplicities at
  both clocks across all groups. Hold normalization and reference
  selection are repeated inside each draw. Drop each cluster in
  turn and also remove each temperature suffix jointly across Ra.
* Mean spatial RMS and RMS spectral energy have different averaging
  conventions. Decompose the native four increments along the two
  faces into temporal mean, first harmonic pair and Nyquist. Use
  [relative phase](../resolve31/propagation.py) referenced to the
  first blind cell on the same path. A zero prediction on positive
  support earns zero agreement. When support itself is absent,
  phase is undefined. Each spatial band of the central forecast
  also has answer-dependent signed and nonnegative scalar bounds.
  Never count those oracles as predictors.
* A **strict** win has lower error than Hold. Measure the win rate,
  predicted frequency, Brier score and AUC both overall and
  conditional on a nonzero prediction. Give half credit for AUC
  ties. Select the highest predicted half with fractional weights
  on tied cutoffs. The signed lower gain is in normalized units on
  simulated neighbors. Among active predictions use fixed cutoffs
  .005, .025 and .075. Report abstentions separately. The rule
  table gives direct error, unchanged Full error, actual rescues
  and losses, signed-coefficient use and both very small and
  strictly zero actions.
* In the external table, Level and Change compare prefix error on
  eight withheld readings to their contrast with zero. Compare
  the final internal estimate to the pre-reveal prediction and
  the post-reveal estimate with hypothesis weights left fixed.
  Halves are by negative standardized external residual. Packet
  and Moving compare unexplained penalized exterior power before
  and after fitting, with final fit power as the stratification
  variable. The counterfactual there reverses time. Report the
  fraction of **all** cases where the exterior metric improves
  and the hidden prediction fails to beat Hold. Distinguish
  exterior observation validation from optimized in-sample fit.

## Rehearsal

Run from the repository root, using an empty destination. This
exercise uses only identifiers from the held experiment.

```python
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from pulse38 import layout, resample, simulation, comparison, report

labels = np.load("labels.npy", allow_pickle=False)
order = np.random.default_rng(38181359).permutation(len(labels))
index = layout.Layout(labels, order)
with threadpool_limits(1):
    assert resample.test()
    blocks = simulation.run(labels, order, Path("synthetic.zip"))
    rows, flags = comparison.build(blocks, index)
    rows.update(report.decomposition(blocks))
    assert report.audit(rows, blocks, index)
```

The full rehearsal passed, including 20,300 paired rows, 312
envelopes, 251,720 stratum comparisons, 1,568 leave-out checks,
5,740 calibration cells, 3,990 lower-bound cells and 84 exterior
diagnostics. These are **synthetic software checks only**. The
curator will use `report.run` for the real packet and independently
recompute all ten local aggregates from the committed forecasts.
