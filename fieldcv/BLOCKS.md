# Reconstructing a contiguous missing region

Run from the repository root with NumPy and SciPy, starting from the [Atlas development views](../atlas/PUBLIC.md). Use a new output path. No remote service or test split is accessed.

~~~sh
python -B -m unittest discover -s fieldcv -t .
python -B -m fieldcv.block_suite --root DATA --po-root PO_ROOT --out NEW_PANEL
~~~

The suite runs 10 initial and 8 additional paired reference draws. For faster local execution the four runners can be sharded by --seeds and --tasks. Pass the disjoint output directories of all four runners to fieldcv.block_summary with --primary overlap or bridge. Source hashes, masks, per-reference budgets, completeness, group means and repeated scores are checked. Raw datasets and weights are excluded. The standard error metric follows [the earlier spatial protocol](SPATIAL.md).

## Controlled interventions

For each of 16 distinct reference objects, discard the whole target block before selecting ceil(remaining positions / 2) labels. The quarter-width strip abuts the centre and can have measurements on both sides. The half-domain removes one whole side. Lake uses the deep half only. All evaluated queries are separated by more than 1e-6 from the full eligible pool. Fixed uses a common alternating phase in spatial Morton order. Complement switches phase on alternate objects with the same per-object count. The latter expands spatial coverage on aligned grids. On unrelated meshes it only changes the sampling policy. AR uses zero or 16 revealed pressure taps. The two design arms have different observations by construction. Compare methods within the same design for equal information.

- **block_legacy** reruns the eight kernel controls on each exact mask.
- **block_run** combines ridge models of boundary moments, driver interactions, spatial features and spectra. The region fit holds out both object folds and contiguous spatial bands. Robust uses the same candidates with object folds alone. Basis transforms use visible covariates. The same axis is available from the block geometry. On degenerate folds with no other eligible labels, cross-validation reverts to object-only exclusion.
- **bridge_run** adds 12 finite spatial kernels using up to 48 visible centres, with and without driver interactions. All three arms compute the same bank and four 80-step mixture fits. Matched uses object-only risk, uniform pools the object and regional risks, bridge weights the folds by similarity of the nearest-label distance to the query distribution. This is a transductive use of the unlabeled query layout.
- **range_run** is a post hoc sensitivity check. Replay the two raw fits, clamp both to reference extrema, and test a risk mixture controlled by the fraction of query gaps below the 95th percentile of calibration gaps. A bounded prediction is a modeling assumption. Physical outputs can legitimately leave the reference range. The replay check compares group errors, not the entire predicted arrays.

Each runner is single-threaded. Wall time includes the common candidate computation and the method-specific solve, excluding data loading and scoring. The 60-second cap is checked after the run. The matched arms have the same source features, candidate bank and solve count. Neither equal FLOPs nor equal latency across historical implementations is assumed. Report the benefit of sampling separately from fixed-information algorithm gains. Exact command timing depends on local contention.

## Local result and limitations

In the additional eight draws, switching the distance-weighted predictor from fixed to complementary labels reduced quarter-strip error by 11.6% on HX and 22.3% on LDC. These effects did not transfer reliably to half-domains. On HX half-domains, only about 42–47% of query distances were covered by the calibration range. Weighting nearby validation gaps can be harmful for remote queries. Against the best mean of the eight historical controls plus joint320, robust, matched, uniform and object_bounded, overlap led in only one of 22 repeat conditions. Its gain over uniform there was 0.17% and the paired interval crossed zero. This is an exploratory comparison against a retrospective minimum. It is not a model selection rule.

All variants are development experiments. Repeated seeds share validation objects and at most four planar half-masks. The range diagnostic was designed after seeing the additional seeds. The bootstrap resamples paired seeds only and is unadjusted. No conclusion about an independent test population, actual PDE uniqueness or unseen-physics transfer follows from these results.
