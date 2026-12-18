# Eight-GPU exterior reconstruction results

After 3,840 fits we committed 4,352 predictions. Each fit had a 90-second
A800 cap, including internal model selection. The maximum was 44.49 seconds.
The reference method used a median 0.214 s, versus 0.074 s for the previous
adaptive kernel and 37.728 s for FNO. The methods did not use identical FLOPs.

|Mean error reduction vs best of eleven external methods|75 sites|300 sites|
|---|---:|---:|
|Within system, five equally weighted families|+2.92%|+6.49%|
|Hold out the complete target family|−17.75%|−18.64%|
|Three response probes on shared trajectories|+1.29%|−0.67%|

The first row improves over the external controls in both layouts, including
the center-most 6 by 6 cells for six of seven fields in each layout under the
secondary pooled RMSE diagnostic. Requiring all eight seeds and all three
pointwise interval checks yields three of five in-domain families in both
layouts. Simultaneous intervals against fixed methods are more conservative.
The prediction rule fails to transfer reliably. Across the whole-family folds
a simple harmonic extension is often more accurate. Conditional estimates
learned from source fields can lose large-scale structure on a new family.
No task in the main comparison beats the full set including same-library
ablations stably in both layouts. A claim of universal transfer or of a
necessary scale-dependent mechanism is unsupported.

See the [protocol](../PROTOCOL.md) and [reproduction guide](../README.md).

* [comparisons.csv](comparisons.csv) records paired estimates, pointwise intervals,
  reselection of controls and stability. External denotes the original ten,
  expanded adds Adaptive, and all_controls includes all fifteen alternatives.
  Positive gain means lower per-object RMSE. Within each task or family,
  repeated seeds are not treated as extra data.
* [fixed.csv](fixed.csv) includes fixed-control and simultaneous intervals.
* [time.csv](time.csv) counts each fitted model once, including the shared
  climate model in each transfer fold.
* [localization.csv](localization.csv) compares pooled RMSE by region and
  orthogonal frequency band. Outer covers two rings of the 10 by 10 gap.
  Core covers the inner 6 by 6 cells. Pooling squared error before taking
  a square root makes this a different estimand from mean object RMSE.
* [parameters.csv](parameters.csv) reweights 35 Rayleigh–Prandtl pairs equally.
  These physical conditions recur across the in-domain partitions.
* [uncertainty.csv](uncertainty.csv) reports finite radius diagnostics for
  in-domain prediction. The climate sensitivity uses 8/9, not 90% coverage.
* [commitments.json](commitments.json) contains the pre-scoring hashes.
  No raw archives, weights, access details or personal paths are included.
