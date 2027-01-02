# Analysis before reference release

The [locked family](LOCK556.md) remains unchanged. The
[estimator](statistics565.py) and [tests](verify565.py) implement:

1. Use all 5,000 simulated objects once per bootstrap sample frame. For a
   given clock and model average the two geometries, seven preselected
   stresses and three training trials before resampling object IDs. Calculate
   candidate minus comparator. A negative difference is better.
2. Draw 100,000 paired bootstrap replicates with replacement using NumPy
   default_rng(891566). Every comparison receives the same ID multiplicities.
   Use percentile intervals with tail probabilities .025 and .975 for the
   nominal summary. For the 28 directed comparisons use tails .025/28 and
   1 − .025/28. This is a conservative multiplicity adjustment to approximate,
   conditional bootstrap intervals. It is not exact finite-sample coverage.
3. Require strictly negative family-adjusted upper endpoints and improvement
   within each of the six array-by-seed cells to report a stable benefit for
   a contrast. A best-in-panel claim requires this for every comparator on
   both budgets. Seeds are not independent validation objects. The contrast
   between the two candidates appears in both directions as specified.
4. Report each stress. Show secondary sensitivity without severe smooth,
   without either smooth, without clean, and for each additional stress.
   Never substitute these for the primary endpoint. Report relative pressure
   without output clipping and report the fraction clipped. For model-based
   selective ranking use the same 205 of 1,024 cells defined in advance by
   the observable cue, including the oracle ranking as a reference only.
5. For BP report all 124 predictions separately by budget and use subject
   averages for real results. Compare global with the three matched models.
   Report counts, extrema, medians and leave-one-out mean ranges without
   revealing subject identifiers or per-subject records. For the simulations
   retain descriptive, unadjusted paired 95% bootstrap intervals with 20,000
   draws using seed 251565. BP tests do not enter the pressure family.
   Constant prediction-range images have undefined dynamic SSIM and PSNR.
   Report the affected fraction and fixed-range convention as well.
6. Keep all 988 expected model-by-condition evaluations, including overlap
   counts and output hashes. Refuse duplicate entries, incomplete shards,
   changed metadata, invalid clipping or risk ordering, mixed authorizations
   and mismatched geometry partitions. No excluded scores or refitting
   after opening references.

The verification program runs independently of the test targets. It checks
indices, metric identities, degenerate ranges, direct sampling against
compressed cluster multiplicities, a counterexample with one reversed
array-by-seed effect, extreme scores on the two additional challenges,
and the five-person leave-one-out calculation with fabricated scores.
