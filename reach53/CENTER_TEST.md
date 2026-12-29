# Can variation in the patch mean corrupt the recovered spatial pattern?

Follow-up after H53 and the outage results. Commit this design before
retrieving the numerical fields below. Do not modify or pool earlier tests.
This extension tests the simultaneous reconstruction mechanism. It cannot
establish active acquisition.

## Mechanism and matched controls

If chart g returns a constant c_g on the patch, unrestricted site weights
w_g(i) create a false gradient whenever the c_g disagree and the weighted
average varies over i. With C the projector removing the patch mean and
M its complement, pool as

    sum_g a_g M f_g + C sum_g w_g (C f_g).

Here a_g is constant over the patch. Adding an arbitrary uniform offset to
each chart has exactly zero effect on the centered output for fixed weights.
This removes a path by which a spatially varying gate can invent structure
from an uncertain offset. It also removes a potentially useful signal.
Use the NoProduct reader and its original logits, averaging logits across
sites for the first softmax. Keep the second softmax and both signed paths.
Hold the auxiliary confidence and the 48 target coordinates fixed.

The old training loss mixes 3 leads equally, weights the full term by
0.64 and uses a target-dependent centered multiplier. Test an alternative
source objective closer to the simultaneous measurement task. Use 0.8
centered plus 0.2 full RMS of the residual divided by the common measured
increment scale, with the original 12-fold protection against tiny scales,
no target-amplitude multiplier and lead weights (0.8,0.1,0.1).
Call this Focus. This is still a scale-normalized surrogate for the
panel-level ratio, not an exact identity. Also test averaging Focus over
all leads equally, and changing only lead weights in the old loss.

* Nominee PartitionFocus uses both changes.
* Partition uses the protected pool and the old loss.
* NoProductFocus, FlowFocus and RelayFocus use Focus on NoProduct, Flow,
  and RelayPlain respectively. NoProduct, Flow and RelayPlain retain the
  original settings in the full comparison.
* EqualFocus, LeadOnly use NoProduct with just the indicated loss changes.
* CenterOnly uses Focus and only projects the mixture **output**, replacing
  its mean with the shared mean. This leaves the possible false gradient.
  All eight new arms use H53 tuning and the same examples, sensor metadata,
  seeds, 135 s and 16,384 update checkpoints. No extra losses, labels or
  architectures are fitted to these fields.

## New test

All 62 candidates in [the innovation comparison](WITNESS_TEST.md) retain
their original weights. Compare 70 readers on all 12 H53 primary layouts,
75 exterior measurements each. Group and average three panels equally.

1. Scatter uses 100 trajectories in The Well acoustic scattering inclusions
   validation chunk 33. Use frames 44–50 as in the order study, quarter
   centers at pitches 1 and 3 and one center at pitch 6. Cluster by trajectory.
2. Rolls uses a new 6 by 4 grid of coefficient pairs, two starts per pair.
   Ra 31000, 57000, 79000, 129000, 171000, 203000 crossed with Pr 0.9,
   1.45, 2.65, 3.55. Seed 10611139 + 1931 times lexicographic row from zero.
   Same mesh, times, centers, refinement and safety checks as [before](CUT_TEST.md).
   Cluster by coefficient pair.
3. Plume uses the first eight rows from the lexicographically first training
   HDF5 per seed of the [PDEArena conditioned collection](https://huggingface.co/datasets/pdearena/NavierStokes-2D-conditoned/tree/777ab1693937a050f4e22c271c4c4797b24952ab).
   20 different files. No target archive enters fitting. Use frames 25–31,
   four centers at pitch 1, midpoint at 3. Group by file. These are new
   trajectories in familiar PDE families, not new governing equations.

Keep all cases. Verify initial hash overlaps, distinct target blocks, row
counts and each source header. A repeated start or invalid group in a primary
panel invalidates the clean joint claim. No replacement. Bind the predictions
and the manifest publicly before releasing answers for scoring.

## Decision

Use the [innovation score](witness_score.py) and paired hierarchical
resampling with seed 4633311, 10,000 draws. Reselect each panel's best rival
for each replicate and metric. Preserve full and centered risk separately.
Require positive lower 95% gain bound against all 69 competitors, at least
six of eight seed wins and full risk ratio upper bound at most 1.01 for
both budgets on all layouts and gap 14 separately. Require at least two
of the same panels to have positive lower spatial gain bounds over the
69 alternatives at both budgets on all layouts. To credit the mechanism
additionally require positive lower spatial bounds against NoProductFocus,
Partition and CenterOnly on both budgets over all layouts. Compare the
paired Focus change on Flow, RelayPlain and NoProduct and the protected
pool change on NoProduct at both objectives. Include all losses regardless
of outcome. Report the best of the original 62 and the 20-method expanded
application set separately as descriptive comparisons.
