# Extra numerical controls and deployment

The paired study arms use [the registered budgets](DECISION.md).
[Dispatch](dispatch.py) uses the exact state at each clock, one
observation layout, contiguous FP32 input and FP32 matrix arithmetic.
It trains neither on target fields nor on anonymous query statistics.
Support, scale and confidence are fitted on the 73,728 calibration
rows. The unadjusted and adjusted actions share the same inference.
A deployment job waits on the lock held by its own training process
before initializing a GPU. No competing fit is launched on that device.

## Regression controls

[Numerical estimators](numerical.py) reuse the H15 tuning grids and
views. They read all study rows (three families weighted equally) for
the feature-product matrices, then balanced subsets of the source
calibration rows for hyperparameters. No target data enter any fitted
quantity. The stacked model uses 384 landmarks in 15 feature/bandwidth
views and four regularizers. Its 61st proposal is always the zero
prediction. The Nyström control uses 768 landmarks. The full linear
solver accumulates double precision cross-products in chunks. Each
of these is one deterministic procedure for one array, outside the
AdamW budget pair. Report fit, initialization and prediction times.

The H15 implementation evaluated source and query features in one
matrix multiplication before splitting the result. It did not train
on query labels or features, but even changing the matrix dimensions
can perturb a sensitive fit through floating point arithmetic. In a
small synthetic check, a feature perturbation below 0.0006 changed
one component of the mixture weights by 0.069. We fit the
combination using the source batch alone. With the original code
fitted using an empty query and its weights applied to the original
query features, the largest absolute CPU difference was 2.30e-7
across the two layouts. Linear and Nyström outputs matched exactly
on that check. Inspect with `python -Bm continuum25.numerical`.

## Evaluation of the fixed action

For the primary reader, each forecast file and receipt is finalized
before the [paired diagnostic](intervene.py). The diagnostic reopens
the committed weights and observations. It never loads labels. It
compares the standalone action to the action recomputed alongside
three input contrasts before writing any diagnostic. The three
contrasts of the deployed predictor are then distinct from a
contrast propagated by a single map. Pairing cannot revise the
deployed fields. Neither the pairing nor the archive order is given
to the deployment model.

For the eight-action development replay only, reuse the single fixed
seed Evolution.Direct and Evolution.Cascade readers. Historical H24
rules, numerical solvers, Trace and TraceJ0 are separately costed.
No budget-matched superiority conclusion can rest on these controls
alone. All methods keep the same observations under a given policy.
