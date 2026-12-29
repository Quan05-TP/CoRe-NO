# Where does spatial error arise?

These extra tests are specified during simulated policy fits and before new acquisitions and outcomes. Primary comparisons in [the specification](PATH_METHOD.md) keep priority. The diagnostics describe opportunities in this sample. They cannot establish whether an estimator could have known the best answer using its inputs.

For FieldStep hold the paid observations fixed. Replay all outputs and compare them with the committed predictions. For the new signed spatial component, let H be the linear span of the four moving supports. Let C be their convex hull together with zero. Report three additive errors in the same units as the primary loss.

1. **Outside the span** is the norm of the residual after orthogonal projection of the true contrast onto H.
2. **Convex restriction** is the additional residual norm incurred by projecting onto C. Enumerate all nonempty vertex subsets. For each, project onto its affine hull and keep feasible barycentric coordinates. Every minimum admits such a face, including at degeneracies where a smaller affinely independent subset suffices.
3. **Choice within the hull** is actual error less distance to C. This quantity includes unobservable fluctuations. A model that places a point near every possible answer may have large choice error even under perfect learning.

For comparison also report the distance to the initial signed line, the initial field error and the actual error. A new span may be better or worse than the initial line. Include sign agreement, cosine, the weighted mass at zero, the estimated change in smoothed potential, and actual relative gains. For the estimated potential compare all deployed iterations with the starting value. Test the implementation with analytic low-dimensional cases, duplicate supports and the zero field. Differences at floating point precision do not establish a geometric advantage.

Reallocate each reader's sealed outputs as in [Census](CENSUS_AUDIT.md) to separate the net advantage over Even into a frequency preference and a conditional matching term. Audit all panels and both budgets, including the sharp hindsight bound with privileged access. Use the original resampling design and report all 58 readers. The hindsight bound is not an attainable baseline.
