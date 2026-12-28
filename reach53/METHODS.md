# Methods and comparison scope

## What is observed

[Measurements](measure.py) are 75 exterior scalar values, validity,
positions relative to the target, and time information. Model inputs do
not contain absolute center location, native grid pitch, solver identity,
case number, source labels, material maps, unobserved velocity or an
interior anchor. A geometry index expands deterministically into these
public features. Each predictor obtains only its own window. Clocks give
mean step duration and relative interval lengths. Secant differences use
observed durations, then a predicted rate is rescaled by the target
duration. This does not interpolate the state. For the canonical task the
last measurement and final target time coincide.

The sources [numerically evolve](SIMULATION.md) wave fields, tracer
advection and a periodic active scalar, mixed with independently sampled
[analytic fields](source.py). Only 16 central increments at each of three
leads enter reader supervision. The same first 69 scalars are available
before each active decision, with layout and mean observed step duration.
The purchase buys two entire three-point traces in one step. There are
no new observations at a later time and no trajectory adaptation.

## Fixed-layout competitors

These are implementations for this task. Report the tested adaptation
and nominal clock, without attributing a score to a paper's native code.
The [protocol](RESERVE.md) fixes the broadest comparison at 47 rivals per
panel including ablations of our own models. A smaller application set is
a separate descriptive contrast.

|Method|Mechanism and adaptation|
|---|---|
|[SHRED](https://arxiv.org/abs/2301.12011)|[Recurrent encoder](references.py) with two LSTM cells and a shallow decoder. Feed the measured locations, masks, levels and finite differences. Decode 48 central values.|
|[Senseiver](https://github.com/OrchardLANL/Senseiver)|[Attention](references.py) from 24 latent queries to sparse sensors, latent mixing and decoding from position queries. Compress the ordered time series at each sensor into a token.|
|Position|Replace latent queries by the target points and retain the same attention setup.|
|[MaskedFNO](https://arxiv.org/abs/2010.08895)|[Fourier layers](spectral.py) acting on a grid with observed values, differences, occupancy, timing and spatial coordinates. Only the central output is supervised.|
|[FLRONet](https://arxiv.org/abs/2412.08009)|[Branch and trunk](spectral.py) with a nearest-sensor grid extension of each frame, relative offsets, and a temporal readout. This smaller model predicts signed increments at fixed query leads.|
|GatedOdd|[Dense control](operator.py) evaluates both input signs, extracts the odd part, and averages over eight local charts.|
|Zero, Nearest|[No change and nearest-site trend](kernel.py). Nearest uses measured time differences.|
|AKR, Kriging|[Spatial estimators](kernel.py) combine kernels or choose one by leaving a whole exterior site out. A missing-site pattern triggers a new factorization.|
|LawMean, LawBest|[Propagation priors](propagation.py) condition a bank of wave spectra and advected textures on the measured record. Either average the 32 predictions or select a single one. The covariance model uses nominal tick indices.|
|Lift|[Single signed decoder](operator.py) retrained for the new layouts, objective and clocks. Only the [historical replay](legacy.py) uses original Cross weights.|
|EnergyOnly, NoProduct|Test which even features gate the signed channels. They preserve signed reconstruction.|
|Bridge|[Analytic spatial continuation](continuation.py) with a learned correction.|
|DeepHead, NoShrink, Flow|[Global and local changes](flow.py) with propagation cues and ablations of feature transfer and spectral gain.|
|Transport|[Learned wave vectors](transport.py) and translation of signed complex amplitudes. FixedWaves, NoRotation, IndependentHead and NoCarrier distinguish several mechanisms.|
|Reach|[Separate frequency groups](operator.py) and orientation mixing. Vary history, coordinates and pooling.|
|RelayPlain|[Primary reader](recovery.py) transforms each window into eight local frames. An even state gates signed local and shared channels. A position-dependent vote returns each prediction to the target chart. Relay restores explicit products, lag signatures and opposite-side exchange.|
|Resolve|[Secondary recovery study](RECOVERY.md) compares retaining spatial components with a family of counterfactual gains. A signed derivative target is computed only on the synthetic labels.|

Spatial and temporal scaling, odd maps and frame pooling are design
choices. They do not constitute a uniqueness theorem. Geometric metadata
can be shared without imposing the same inductive bias on every method.
[Source-only tuning and equal clocks](schedule.py) control the data draw
and the optimizer budget. They do not equalize exact inference FLOPs,
parameter counts or the cost of developing an architecture.

## Choosing an observation

The [covariance design](decision.py) conditions a discrete prior mixture
on the common data and marginalizes its unknown level. Both within-law
and between-law uncertainty enter the joint covariance. For the six
entries of a pair let $A$ be the covariance block, $C$ the cross-covariance
with the targets, and $V$ the target covariance. Minimizing squared error
over linear updates gives residual covariance $V-C^T A^{-1}C$ for
invertible $A$. The implementation adds a small diagonal ridge and uses
a contrast-weighted combination of square roots as a ranking heuristic.
This approximation is distinct from the expected RMS of a learned reader.
Variance ranks by uncertainty of the additional observation alone.

[Paired](actions.py) scores pairs from the common history, geometry,
covariance features and learned endpoint interactions. It compares
the actual source losses from a frozen reader for all 45 pairs on one
realization. NoSignal removes sample-specific evidence. NoPairs sums
endpoint utilities. NoPhysics removes the covariance terms. Direct regresses
all 45 scores without the joint endpoint features. Absolute changes the
normalizer. Fixed minimizes source mean cost per layout. Original is
action zero. Uniform is the exact expectation over the 45 actions. Each
fitted policy sees the same source outcomes for a given reader, seed and
clock. Hindsight uses labels and can never be deployed.

## Prior work and limits

[SCOPE](https://arxiv.org/html/2609.36527v1) uses a teacher for complete
training fields, joint latent and field supervision, and additional
readout training. [LASER](https://arxiv.org/html/2604.19355v1) considers
sequential sensing with a learned continuum-field dynamics model.
[Flow field reconstruction with sensor placement policy learning](https://arxiv.org/html/2605.14137v1)
optimizes a constrained policy for mesh placements using reconstruction
reward. These methods address related concerns with different training
information or action spaces. Neither learning a value for a new sensor
nor using a latent prediction target is novel in isolation. Additional
controls in [the auxiliary study](AUXILIARY.md) must be distinguished
from exact reproductions and from the reserved comparison.
