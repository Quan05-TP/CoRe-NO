# Reproducing the two-host readout

[Decision](DECISION.md) · [mechanism](MECHANISM.md) · [input](curation.py)
· [receipts](receipt.py) · [scoring](evaluate.py) · [paired comparison](comparison.py)

## Before opening any outcome

Run the 48-reader experiment with the single published exterior record.
The H36 queue uses a predecessor completion check and slot mutex. A
queued process is not a training process until the check passes.
The model receives a shuffled measurement matrix. The separate labels
and inverse permutation belong to the evaluator. The ordering digests
and cluster mapping are in [layout](layout.py). Metadata indices can
be re-created using `curation.metadata(args)` for the four work
directories in order H35, H34, H33, H32. Save the NumPy matrix as
`labels.npy` alongside the exterior release.

On the training storage host call `receipt.write(home,code,mask,dest)`
only after the eight output-completion flags. The collector verifies
the source hashes, fitted weights, two checkpoint clocks, seed draws,
A800 identities, forecast hashes, native slice and reconstruction of
the scalar and spatial adjustments. The local curator uses
`curation.approve` to check the returned digest and receipts against
the release and ten CPU forecasts. Publish **both** resulting files
under commitment before proceeding. This is an investigator-controlled
split and audit trail. The GPU identities are truncated digests.

## Evaluator

The independent NumPy packet is built with `courier.build(dest)`.
Its manifest is
`aeeccdd434dc41c81058d4f90eea9e0622231b725929b8bb46afe112b01a4bb9`
and its ZIP digest is
`350e489e6a293122959b0eaa8ee9be5b68c8b099f66edca1138277c18f250481`.
No learning or curation module is in that packet. After commitment
`courier.targets` checks the complete archive inventories again,
decodes the signed 160-cell strip and includes the committed CPU
forecasts. `evaluate.run(home,canonical,path,digest,dest)` verifies
each of 772 GPU archives, joins each of the 11,067 forecast vectors
per case to the original ordering, and writes full-precision cluster
means with diagnostic moments. Keep this return packet outside Git.
`report.run` checks all digests, independently recomputes the ten
local controls, tests raw and normalized identities, unit perturbation
bounds and calibration consistency, and writes tables and a receipt.

* In the combined TIDE bootstrap, the last entry for Tracer is 8.
  It pairs with 6 for Buoyancy. Shared entry 7 is seventh in both.
  All clusters within each panel have equal window counts. This
  permits exact aggregation from 680 panel-cluster cells. There
  are 673 distinct cluster names. None is a claim of independence
  between physical laws.
* Seed and cluster multiplicities are drawn independently from
  uniform multinomials using generator seed 36120371. Their outer
  product multiplies the cluster cells. Share seed draws across
  every panel and both clocks. Renormalize each panel by Hold
  inside each draw. Use linear percentile interpolation. Keep
  both pool reselections, selecting by risk after aggregation
  or separately within each panel before aggregation. All gains
  are 100 times one minus primary risk over comparator risk.
* A zero denominator makes its ratio undefined. Any undefined
  draw leaves the corresponding interval undefined. Descriptive
  groups have no bootstrap. Tables retain undefined results as
  `nan`. No tolerance is used to convert a tie into a win.
  At the upper half cutoff all tied scores get equal fractional
  weight. Calibration is calculated per seed without pooling
  dependent events. An AUC with no positive or negative example
  is undefined. AUC credits ties by one half.
* The native 160-cell series has four increments by four rows
  by ten columns. Pair both faces by inward depth. A unitary
  four-point temporal Fourier transform yields DC, two conjugates
  and Nyquist. Report RMS error on each part and the original mean
  spatial RMS. These metrics aggregate differently. Relative phase
  uses the nearest blind cell on the same path as reference for
  each field. A target amplitude of zero carries no phase weight.
  An absent forecast on supported truth earns zero agreement.
* Projection-specific signed and positive limits use each case's
  true outcome to optimize a scalar. They are retrospective upper
  bounds for that fixed direction, never competitors. The spatial
  decomposition is mean, row, column and interaction. With a
  zero-length proposed direction the best residual is the full truth.

## Test without real outcomes

From the repository root run the Python snippets below. Use an
empty scratch destination and a machine with NumPy and threadpoolctl.
The first draw is the existing sample permutation, independent of
the bootstrap. The real label strings here are identifiers only.

```python
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from frontier36 import simulation, layout, comparison, resample, report

labels = np.load("labels.npy", allow_pickle=False)
order = np.random.default_rng(3528011).permutation(len(labels))
index = layout.Layout(labels, order)
with threadpool_limits(1):
    assert resample.test()
    blocks = simulation.run(labels, order, Path("synthetic.zip"))
    rows, flags = comparison.build(blocks, index)
    rows.update(report.decomposition(blocks))
    assert report.audit(rows, blocks, index)
```

The first dry run caught a potential last-bit discrepancy between
sums on noncontiguous and contiguous arrays on exact zero-action
ties. The evaluator now uses contiguous double-precision rows for
both. A complete rerun on synthetic fields verified all 11,067
forecasts, 87 overlapping strata and both clocks. These checks
include 21,336 paired rows, 432 envelope comparisons, 11,264
leave-one-out checks, 112 decision rows and 4,800 depth summaries.
No predictions, outcome values or metric definitions changed.
