# Resolving response ambiguity with a second observation

[Question, cases and criteria](TEST.md) · [Source and budgets](../design43/DECISION.md)
· [Room inventory](isobel_manifest.json) · [Thermal inventory](porous_manifest.json)
· [Controls](protocol.py) · [Development](DEVELOPMENT.md)

## Decision before reading the observations

Predict one signed increment at 16 central sites of an unseen system.
Choose **Resolve.Learned** for the two training limits, all rooms and
both porous planes. It is the development action called NoCensor, with
the full conditional design correction and coefficient 0.35.
The counterfactual Learned pilot including a second censor is now named
Censor. Freeze these choices before any test exterior reaches a model.
The scientific reason for keeping the two public tests together is that
coherent room reflections may carry information past an empty interior,
whereas a long sampling interval may erase that information in convection.
No change in gains, sample composition, sign or report times by system.

## Response model

A single prefix-only policy and one response model are trained on
[the H43 source](../design43/diversity.py). At training time the
policy sees paired changes of error for each allowed program in a
subset of rows. A separate causal task forecasts 12 available readings
from the earlier 55. A classifier sees its likelihood improvement over
zero change and examples constructed by replacing whole past frames
with other histories. This classifier can be wrong under shift.
It controls the neural response amplitude.

At test time, compare 684 [spectral hypotheses](dispersion.py) using
only the acquired observations. For each range of spatial and temporal
frequencies, a shared radial variable u in [0,1] and a direction uniform
on the sphere yield the autocovariance

    K(Δx,Δy,Δt) = ∫ sinc(k u r) cos(ω u Δt) du
    r² = (a Δx)² + (Δy/a)²

where sinc(z) = sin(z)/z. No physical units are supplied. Include
independent snapshots and Gaussian sweeping as competitors. A second
dictionary of 666 [transport hypotheses](transport.py) integrates
random sweeping about a nonzero mean direction, with competitors for
the zero and independent alternatives. The two dictionaries overlap.
They are separate, deliberately tempered likelihoods. Their masses
are not joint posterior probabilities.

Project away the unknown level in an orthonormal contrast basis Q.
For b = Qᵀx, d = dim(b) and covariance V in that basis, angular density
is proportional to det(V)^(−1/2) (bᵀ V⁻¹ b)^(−d/2). Integrating out a
positive scale has the same dependence on the hypothesis. Use equal
class masses within each dictionary, temperatures 3 and 2 for spectral
and transport likelihoods. At constant data the zero-contrast formula
is degenerate. Use the implemented floor and retain the constant-input
test. Cross-covariance from the contrasts to the increment gives
the conditional linear estimate. This uses complex phase implicitly
through the signed variation of the covariance over time and space.
Averaging is over candidate *responses*, never root angles.

[The action](response.py) combines the neural proposal, wave-only
conditional response and transport estimate. It discounts very short
waves, non-Gaussian pulse shapes and slow frequencies when judging
the diffuse-field model. The transport term is weighted by the
inferred activity, amplitude and support for motion. This blending
map and its constants are heuristics chosen during development.
They do not give a universal calibration or an optimal estimator
under the reported mean spatial RMS loss. Test the risk head separately.

## Which queries could resolve the disagreement?

Given an acquired history H, write Z for the unknown central response
and B for several possible second readings relative to the observed
mean. For hypothesis i let μᵢ and Σᵢ denote the conditional mean and
covariance of (Z,B). Under the selected mixture weights wᵢ,

    Σ = ∑ wᵢ Σᵢ + ∑ wᵢ (μᵢ − μ)(μᵢ − μ)ᵀ.

For one possible purchase J, fit an affine increment to centered Bⱼ.
Expanding the conditional squared loss of Z − μz − L(Bⱼ − μⱼ)
gives the normal equation L Σⱼⱼ = Σzⱼ. The reduction in expected
squared error at its solution is

    tr(Σzⱼ Σⱼⱼ⁺ Σⱼz).

It is nonnegative and vanishes exactly when the cross-covariance is
zero, since a zero-variance direction is constant almost surely. This
is optimal among affine updates for the stipulated moments. In the
special case of two equally likely laws and no within-law covariance
between the query and the response, the between-law cross-covariance
is (μz,1 − μz,2)(μⱼ,1 − μⱼ,2)ᵀ/4. A query that separates two laws
matters here precisely if those laws disagree about the target.
A distinction outside the family or a nonlinear benefit with zero
covariance can still be missed.

[Implementation](ambiguity.py) uses the spectral dictionary, a relative
ridge of 10⁻⁷ and conditional scale bᵀ V⁻¹ b/(d−2). Normalize residual
trace by the weighted prior target energy at that scale and use its
square root as cost. Combine differences of costs with the source
policy scores, scaled by 0.35 and the spectral wave mass. Initially
evaluate each fixed program of eight additional scalars and use
the better completion for each first move. After four measurements
recompute the joint moments conditional on those actual reports and
compare the remaining purchases. The first decision is a one-step
approximation. It does not solve the full adaptive control problem.

## Checks and comparisons

Keep all 41 existing fits per seed with their original weights.
Add ten independent models per seed, with only the original 253,440
source rows. All fits use the original seed-specific training draws,
batch 128, fixed 32,768 steps and a separate checkpoint within 270 s.
The budget includes factory construction, including moment operators.
Inference has no latency cap and the times are reported. Comparisons
control for training budget, not identical total deployment cost.
Each method gets exactly 67 + 4 + 4 external scalars.

There are 199 trained method and policy combinations, seven classical
or static entries and 13 replay scores per budget and seed.
The practical pool has 177 entries, including all H43 methods and
six alternative decoders on the exact same selected reports. The
matched pool has these six and the 13 other policy models with
their path forced to the nominee's observation program. The full
study pool also challenges the nominee with every intervention.
New design interventions remove the moment correction, remove the
between-law term, or pretend that the dynamics will be revealed
after the purchase. New decoder controls include reversing the phase
contribution, dropping flow or waves, and several blends or null
thresholds. They reuse one model and never request extra inputs.
They are not independent fits. Report every check in [TEST.md](TEST.md).

## Frozen files

* Training and prediction manifest SHA-256
  `7b23b227eb61c71dffc78bbeb5716700553ff3b96448ff6f5e5062c30f3161c8`
* Protocol SHA-256
  `c9c1ccef3ceaa890bd160b60967430fc01092b56f2016ec61e9d2b1f70b4b7a9`
* Post-commit reducer manifest SHA-256
  `f47ee678aa4a4a4daa63a3eebf71ccacc5e2ab69b1d74bc34930e95b98c76274`
* Output schema SHA-256
  `940ccccc9ea7faf92affef8156c8d6bf75d0c303b5701405adb62490fdb31769`

The deployment reads the exact source array and all old weights from
the H43 run. Each new worker waits for its H43 process to close before
entering CUDA. Local CPU references and all GPU outputs enter one
joint commitment before the target courier can open either sealed file.
Use `python -m alias44.check` and `python -m alias44.selftest` for
synthetic checks. Packaging with `python -m alias44.package DIR DIR`
needs the matching H43 package in DIR. Use `python -m alias44.scorer DIR`
to reproduce the separate reducer. The remote service, SSH configuration
and credentials are deliberately outside this research repository.
