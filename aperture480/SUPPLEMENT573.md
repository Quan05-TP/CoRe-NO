# Does the risk map recognize a lost edge at the same place?

[Secondary analysis](alignment573.py) · [Main analysis](STATS565.md) · [Scope](SCOPE568.md)

This is a supplementary stress test formulated after development and before
opening the test reference arrays. It does not change any model, support
used by the original endpoint, primary comparison or reporting rule. It
addresses a specific loophole. A method that prefers empty regions can
win on absolute gradient residuals without indicating which edges are
recoverable.

## Signed agreement

Take the pressure estimate after the locked clipping operation. In one
8 × 8 cell, write $p,t$ for the vectors of forward horizontal and vertical
differences of estimate and target, using the same interior pixel locations
as the primary code. Define

$$s(p,t)=\frac{2\langle p,t\rangle}{\|p\|^2+\|t\|^2}
      =1-\frac{\|p-t\|^2}{\|p\|^2+\|t\|^2}.$$

Give the all-zero pair score zero. The same score applies when one gradient
is identically zero. Cauchy–Schwarz and the arithmetic–geometric mean
inequality put the score in $[-1,1]$. Reversing a perfect edge changes 1
to −1. Disjoint gradient supports give zero. Scaling both by the same
nonzero factor preserves the score. Scaling one by two gives .8 for an
otherwise perfect edge. A blurry edge can still have positive overlap.
These tests concern gradient agreement rather than semantic structures.

## Matched intervention pairs

For each simulation, array, seed, clock and method, use every unordered
pair from the seven primary measurement conditions. The two extra
challenges do not enter this analysis. For each pair use the **intersection**
of the two uncorrected cue supports defined in the main protocol. The
**matched** subset also requires the smaller local gradient RMS to be at
least .8 times the larger in each of the following three quantities.

* Uncorrected cue
* Predicted image
* Predicted image minus cue

All supports are determined before consulting agreement with the reference.
The last two conditions use predictions and can induce selection effects.
Report the two analyses separately and report eligible counts. Do not
compare raw agreement between methods as if they had selected identical
cells.

Within each record rank the risk over all 1,024 cells with midranks for
ties, before the support restriction. A smaller rank predicts a better
result. This removes any common monotone transformation within an image.
For a particular cell shared by interventions $a,b$ define

$$g=\tfrac12 \operatorname{sign}(r_b-r_a)(s_a-s_b).$$

It is the gain in signed agreement from preferring the more confident
member over choosing uniformly, treating a predicted tie as a fair coin.
Its perfect-information upper bound is $|s_a-s_b|/2$. A static location
prior over the same grid gives identically zero. The same is true of a
per-image recalibration of such a prior by a strictly increasing transform.
This is a diagnostic on paired interventions. It is not a test-time method
for requesting an additional scan.

Calculate the same gain using cue gradient energy, reconstructed gradient
energy and change energy. Test both orientations of each simple ordering.
A further control shifts the risk map by 11 and 17 cells with wraparound.
The truth determines the agreement values and upper bound only. There is
no regression on test outcomes and no tuning of signs or matching ratio.

## Estimand and falsification

Average cells within each pair. Give an empty pair zero gain and report
its frequency. Then average equally over the 21 pairs, training seeds,
arrays and clocks for each object. All 5,000 objects retain equal weight.
The principal diagnostic concerns **separate** on the matched subset.
Use a paired object bootstrap with 20,000 draws and seed 88573, reporting
a distinct family of eight two-sided Bonferroni intervals for its mean
gain over random choice, the six simple policies and the shifted risk
control. Positive lower bounds against all controls would support
incremental ranking information in this restricted comparison. Failure
against a simple control weakens that interpretation. Publish results
for all methods and conditions descriptively. No individual cell, seed,
array or intervention is an independent observation.

Even complete success would establish neither conditional independence
from all possible shortcuts nor uniqueness of the latent object.
Interventions may differ systematically in difficulty, the common support
may miss crucial areas, and a calibrated uncertainty scale is a separate
question. The [linear recovery bounds](DEV561.md) do not hold automatically
for these nonlinear reconstructions.

## Execution

Use the same release and paired plan as [the replay](REPLAY571.md). The
fixture can run before reference release. After the main scoring run,
start one process per global GPU slot, with only its own CUDA device
visible. When all eight receipts are present, run the final reduction once.

```bash
python -Bu "$code/alignment573.py" fixture
python -Bu "$code/alignment573.py" "$study/alignment573" "$slot" "$sealed" "$plan"
python -Bu "$code/alignment573.py" "$study/alignment573" reduce "$sealed" "$plan"
```
