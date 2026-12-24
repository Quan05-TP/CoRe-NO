# Changing the propagation grid without observing more points

This extends the [front-end comparison](FRONT.md) with a matched
numerical control in the variable-medium branch. The control uses
the same 75 readings, priors, candidate set and initial fits as the
learning procedures. The [original bank](paths.py) is retained.

1. Choose two candidates by ascending normalized fit residual plus
   .0015 times the squared prior deviation minus .006 times proposal
   log score. Reconstruct their source and speed parameters by
   [repeating](tangents.py) the 40-grid inversion with identical
   starts. Save all differences from the previous values.
2. On that grid compute 75 exterior and 16 interior sensitivities
   to all continuous nuisance parameters by forward differences.
   The prior bounds and speed clipping are unchanged. A local
   response on a clipped degree of freedom is one-sided.
3. [Repeat](refit.py) propagation on an 80-grid using the inferred
   physical parameters. Keep this as a new control. Reoptimize on
   the fine mesh, with at most 24 further L-BFGS-B iterations and
   the same exterior objective and penalties. Keep the reoptimized
   control separately. Save the predicted four-step strip histories,
   fitted surface signals and costs. In no step are the *measured*
   field, the hole or the answer resampled at a finer resolution.
4. For the [external bank](mesh.py) apply this to all traces originally
   routed to heterogeneous propagation. Save all failures. Every
   reader in this comparison pays for the same full computations,
   with no reliance on the public labels or the private grouping.

### Development

Mean spatial RMSE reduction over zero change on the first 64
simulated development cases (32 per material). These include the
32-case pilot. Each row averages the **same two** exterior-selected
proposals at each point. The first three columns are strong controls
on this prior. The diagnostic column uses a source tangent projection
of the effect of the finer mesh, evaluated on the original grid.
See the [projection principle](CLOCK.md).

|Array|Original|Finer grid|Finer grid refit|Source projection|
|---|---:|---:|---:|---:|
|Long|28.70|33.93|35.01|33.64|
|Short|13.32|15.95|15.87|14.31|
|Long strata|25.99|31.85|34.94|30.81|
|Long smooth|31.53|36.09|35.09|36.57|
|Short strata|5.49|6.54|8.02|6.16|
|Short smooth|21.47|25.73|24.04|22.79|

The average short-window normalized squared exterior error falls
from .02661 to .01795 after fine-grid refitting. There is no matching
gain for the central action on these same cases. A better fit on
the observed boundary is not a certificate of the correct evolution.

~~~sh
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.refit OUT "$mode" fit fit=2304 cal=384 check=256 dev=384
    python -Bm transfer24.refit OUT "$mode" report dev=64
    python -Bm transfer24.mesh OUT "$mode" MATCHING_FRONT_MANIFEST_HASH
done
~~~
