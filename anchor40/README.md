# When a guaranteed step goes the wrong way

[Norm argument](NORM.md) · [Local law test](orbit.csv) ·
[Post-release controls on H36](historical36.csv)

These are exploratory diagnostics. The code uses no H38 evaluation
readings or labels. The first test uses artificial training and
verification folds from the H38 **simulator** and H27–31 history.
The second test requires the H36 answers. Neither test replaces H38.

## A bound on the supplied laws can miss the conditional law

Start with 13,056 simulation pairs, 192 per stratum. Match only the
reflection-complete subset of 72 exterior readings. Work relative to
their temporal RMS, align sign and up to two reflections, and pick 64
neighbors for each of three metrics. A source row counts at most once
in each metric. No other evaluation query is used. A reflection
preserves instrument geometry but need not preserve the physics.

Evaluate on a disjoint simulation fold with the same size and on the
12,768 released histories. No identical input vector spans the two
simulation folds. Use mean window RMS on the final 4 × 4 change.
Positive skill is percent reduction over a zero change (Hold), averaged
equally across strata or historical panels, without replication claims.
JointHold maximizes a common lower bound on improvement over Hold under
the three supplied empirical laws. The CSV also records corrections
around the mean, geometric median and local ridge estimates.

| Data | Mean | Median | JointHold | JointHold positive | Predicted lower gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simulation | −1.201 | 1.587 | 1.344 | 52/68 | 0.880 |
| History | −6.276 | 0.280 | 0.371 | 21/38 | 0.656 |
| H31 Wave-Gauss | 0.850 | 8.071 | 4.197 | 1/1 | 1.315 |
| H31 Mantle2 | −72.410 | −24.385 | −9.249 | 0/1 | 1.508 |

The largest panel-mean optimization gap for JointHold is below 0.00090
percentage points in simulation and 0.00045 in history. The lower
bound holds for all the supplied laws in these tests. The outcome
column can go far below it on historical data. A small optimization
gap gives no guarantee that the selected source laws span the true
conditional distribution. This rules out treating in-library consensus
as a test of recoverability. More simulation than 192 cases per
stratum, better metrics, or a larger uncertainty set could all change
the result.

## What can a small supervised predictor exploit?

The H36 control borrows the target labels of **other trajectories of
the same panel**. It is infeasible in the primary transfer task.
Hold out an entire cluster at a time for up to 32 clusters and use 8
grouped folds above that. Cross-fit linear and cubic kernels using the
normalized levels and temporal differences. Include a control with
random signs per training cluster. Use all three penalties without
selecting the best after scoring.

For the most regularized cubic fit (3), core skill is −0.94% on Smoke,
−0.57% on Tracer, −0.46% on Buoyancy, −3.17% on Room and +1.38% on
Wave-Gauss. This demonstrates the limitations of this kernel and
sample size. It cannot establish a physical impossibility. Room is
an important counterexample because trained transfer methods achieve
substantial positive skill there in [H36](../frontier36/TABLES.md).

## Reproduction

Run `python -m anchor40.minor` and `python -m anchor40.test_orbit`.
From `anchor40` import `source, audit, headroom`. Use empty output
paths and the independently verified artifacts of each prior experiment.

```python
source.prior(roots, data / "control.npz")
audit.run(data, h38)
audit.audit(data, h38, data / "control.npz", data / "orbit.csv")
headroom.run(36, h36 / "run", answer_archive, data / "historical36.csv")
```

Here `roots` is the simulator root tuple used by `pulse38.stream`.
The archive reader checks the mask, scoring code, answer and commitment
digests, then reconstructs the historical Trace score as an alignment
check. Data and evaluation answers are excluded from Git.
