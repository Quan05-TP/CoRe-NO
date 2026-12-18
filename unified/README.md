# Response transport for missing interiors

Can one correction predict an unmeasured central block from external data and a few labeled locations on *other* objects? Here the estimator sees six external approximations per scalar channel. The mapping from physical inputs to those estimates is still domain specific. The shared decision rule has no system index and no trainable head per PDE. See [fixed comparison](PROTOCOL.md) and [results](RESULTS.md).

## Reproduction

Run from the repository root on Linux with NumPy, SciPy, requests and CUDA PyTorch. Use shared storage and eight independent GPUs, four on each host. SC comes from the [MIMONet release](https://zenodo.org/records/21986357). Its [paper](https://doi.org/10.1038/s41467-026-77463-7) describes the original task. Here the source labels, sparse sites and center metric differ. Keep the data outside Git.

```bash
export WORK=/absolute/shared/path/to/a/fresh/run
bash unified/run.sh prepare
# Run the next two commands concurrently on their respective hosts.
OFFSET=0 bash unified/run.sh node
OFFSET=4 bash unified/run.sh node
# After both hosts finish, retain both printed digests independently.
bash unified/run.sh commit
POOL_HASH=FIRST_DIGEST LOO_HASH=SECOND_DIGEST bash unified/run.sh score
python -B -m unified.bench --cache "$WORK/ctx" --out "$WORK/bench.json" --local-kernel
python -B -m unittest discover -s unified -t .
```

Replace the two digest placeholders with the 64-character hex strings. The held-out target is not needed for training or committing predictions. A new run has different timing and seal hashes. The seal enforces completeness and detects subsequent changes. It does not prevent someone with filesystem access from reading an independent dataset. The scoring process obtains the official SC target after both forecasts are pinned. The simulated fine solves occur during evaluation.

## What is shared

Let a,b,c,k,l,h denote the six estimates. Use D = a − b and H = h − c. For the numerical adapters these are the last increment and the high-frequency component of the first update. For SC they are differences between alternative flow and heat approximations. The prediction uses one six-vector of coefficients across objects, domains and channels on D,H and their differences from four-neighbor and Gaussian averages. Neighborhoods include known physics predictions only. A normalized iterative robust regression puts weight on the accessible training sites closer to the unobserved block. A separate robust gain model learns square-symmetric multiplicative templates on pooled sources, screening them on disjoint objects and inner strips of the measured exterior.

The reliability factor g is E / (E + 100 R + ε), where E is the sum of within-object mean squares of D and H, and R is the mean square of l + h − b − c. Prediction is (1 − g) times the gain estimate plus g times the transported estimate. The factor encodes compatibility with an additive decomposition. It can implicitly distinguish physical representations. In particular the simulation packet is additive by construction. This is a real limitation of the unification claim. The rule is equivariant to a common nonzero rescaling away from numerical cutoffs. That algebraic property supplies no guarantee of smaller error or extrapolation to new physics.

The four simulations have full coefficient and source rasters, prescribed boundaries, and a known grid. At each of two steps the shared prior evaluates a local residual on the reference grid, restricts it to the 18×18 system, reuses its coarse factorization and restores a damped high-frequency diagonal correction. This is related to classical multigrid defect correction. Continuing for three and four steps is an important time-matched control. An external-only experiment with known equations addresses a different identifiability question from reconstruction with unknown forcing.

## Interpretation

Transport is the primary method. Shared is the neural increment model retained as a comparison. Bootstrap randomly reweights source objects in Transport. Band omits spatial neighbors, Unrestricted retains wall points and LogGain isolates the multiplicative component. LocalKernel uses the same directions and a localized basis. Fixed and FixedTwo are development-informed constant extrapolators. Anchor through Sixth are all six unmodified estimates. The random landmark kernel and the neural controls also receive the same external summaries. Their compute ceilings match, their architectures and actual runtimes differ. The neural controls share the draw sequence and number of updates. These are controls for correction models, not a comprehensive comparison of neural PDE solvers.

For legacy development, [legacy.py](legacy.py) cross-fits the pre-existing, domain-specific physical adapters, [old_context.py](old_context.py) adds neighborhood terms and training-only scales, and [branch.py](branch.py) omits each pair from calibration of the shared correction. Legacy labels have previously informed design. The six tasks use a different scoring convention. Never average their absolute errors with the new physical-unit test errors.
