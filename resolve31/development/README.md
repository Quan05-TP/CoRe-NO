# Development evidence for H31

The [probe table](probe.csv) reports **development** trials. No row belongs
to the H30 or H31 evaluation. For each of 16 locally trained networks we
record the tested readouts. Two repeated network evaluations were collapsed
by seed and architecture. This is an exploratory table with 152 unique
configurations. It is unsuitable for ranking final contenders.

[Training](../extended.py) uses 8192 updates with batch 20 and four
intervention views of each draw, on a consumer GPU. The conditional-risk
fit and the physical dictionaries are smaller than the scheduled experiment.
[Evaluation](../validation.py) reports 100 times one minus mean field RMSE
divided by mean RMSE of a zero increment. Higher is better. A column is
one group, independent of the number of other columns it resembles.

* Short and Long are synthetic acoustic propagation cases.
* Roll64 and Roll80 are 2D simulated convection at two resolutions.
* Plume is the simplified Stokes generator.
* Horizontal and Vertical are synthetic 3D convection slices with free slip.
* Carrier, CrossFlow and Oscillator are additional simulated histories.
* Wave-Layer through Roll come from the already released H29 benchmark.
  These outcomes were used to reason about the design, never as examples
  in optimization or conditional risk.

## What the pilots changed

Across three LiftNative seeds the phase actions lift synthetic short and
long acoustic scores from 59.67 and 31.27 without phase to 72.20 and 39.46.
On the two released layered and Gaussian wave groups they have a small
cost. The same model reaches 63.70 on the simulated Stokes field but
−1.65 on the released 3D flow. Its network alone reaches −9.21 there.
This supports testing transfer of the mechanism separately from fitting
its synthetic source. None of these numbers establishes superiority to
Trace or to the strongest control on a new system.

Readout, covariance and family modules are exploratory code. The exact
production methods are defined by plan.py and the preregistration.
