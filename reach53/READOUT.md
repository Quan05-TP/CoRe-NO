# H53 scoring details recorded before unsealing

This is an implementation note for the [reservation](RESERVE.md). It
does not change its primary or secondary endpoints. The initial-array
audit was run without evaluating any predictions. All 100+100 pressure
starts were distinct, both within and between the panels. None overlapped
1,827 available prior pressure hashes. All 304 smoke starts were distinct
from one another and from the 504 available prior smoke hashes. All 240
Euler and 40 planet starts were distinct in their respective archives.
There is no historical hash inventory for those last two comparisons.
Therefore draw independent pressure clusters within each panel and keep
the two panel weights at 0.1 each. Retain the coarser clusters specified
for the other panels, even if initial hashes are unique.

* Record the source radius quantile on all horizon-zero examples in
  the stage 6 bank. Use linear interpolation of sorted standardized
  errors at probability 0.9. For each frequency group score the norm
  of its projected signed error divided by four. A win is a strictly
  smaller norm than predicting zero in that group, with ties counted
  as no win. Record probability calibration, rank of absolute band error
  by radius and risk after retaining the best 25%, 50%, 75% and 100%
  according to predicted win probability. Use midranks for correlations
  and expected partial mass when a retention cut falls within a tie.
  Fractions and Brier scores are per-window averages within panels and
  seeds. A single constant prediction has no correlation.
* The reservation mentions perceptible changes without a numerical
  threshold. As an exploratory check only, use nonzero full increment
  with contrast RMS at least one tenth of full RMS. This dimensionless
  convention is not a sensor noise floor. Show the retained counts
  and never substitute the subset for any primary number.
* For exact action-averaged loss, compute each error norm before
  averaging. The mixed cost is 0.8 times the centered norm plus 0.2
  times the full norm. Normalize its sum by the mixed cost of zero.
  Report a hindsight minimum for each cost separately and do not
  include it in the competing policies. On a reader swap, Fixed uses
  the source losses for the selector's training reader. Additionally
  report the fixed design for the evaluation reader. Both use exactly
  the same 69 plus 6 budget. Only the matched, primary reader contributes
  to the active criterion.
* The training clocks have a fixed-update and elapsed-time checkpoint.
  Include per-method batch-128 forward times with synchronization and
  without data assembly or disk writing. GPU timings from different
  phases and grouped CPU timings for all six classical controls are
  descriptive throughput measurements. Keep rollout simulation, selector
  training, evaluation cache and deployed purchase costs distinct. The
  original historical Lift replay uses the old weights on CPU, with
  relative locations and values only. Report it outside both envelopes.
* Empirical confidence intervals use the paired cluster and paired seed
  procedure in the reservation. A method-specific win is measured against
  the best of the alternatives, recomputing their minima per bootstrap
  panel and metric. Averaging the per-panel minima imposes a harder
  standard than comparing to one fixed learner used everywhere. For a
  seed sign, compare to the envelope recomputed for that single seed.
  Show nominal family signs alongside the recomputed joint intervals.
  A new endpoint introduced after unsealing remains exploratory.
