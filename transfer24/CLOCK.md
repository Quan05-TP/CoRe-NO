# Known and unknown sampling laws

The following mechanism was developed on the spent [H21 archive](../observatory/h21/DAMPED.md),
while the two [common computations](FRONT.md) were in progress on
blind exteriors. No reader is linked to their output here. Run a
**supplementary** matched-physics comparison preserving the entire
original bank. Charge every mechanism using the expanded library for
its entire construction, including failures, restarts of support
search and the conventional numerical prediction below.

### The bottleneck on nearly noiseless waves

Retrospectively after [two repairs](RESPONSE.md), 7 and 22
of 1200 long and short cases had an exterior relative squared
residual over 1e−7. Keep several [separated speeds and supports](beam.py)
instead of the first plausible Gaussian pulse. For each support count
choose at most two starts per speed, up to 14 starts from the best
measured supports at 14 speed peaks and the local speed. Compare all
using the selected exterior only. In the remaining cases use an
[area-preserving merge and split](split.py) for failed close supports
and a wider search using 30 peaks and 56 starts per count.

|Stage|Long gain vs zero|Short gain vs zero|Unresolved long / short|
|---|---:|---:|---:|
|Two repairs|99.71218|98.89695|7 / 22|
|Beam|99.99711|99.86557|0 / 3|
|Wider beam after beam|99.99711|99.97543|0 / 1|
|Beam, split, wider if necessary|99.99711|99.99792|0 / 0|

Inspecting the **historical** long-window fit helped identify merging
as a possible failure of the short-window inversion. No paired-window
information enters the split itself. This choice and the later clock
analysis are retrospective. A fresh test is essential.

### The small discrepancy after fitting

The [ZEBRA appendix](https://arxiv.org/html/2410.03437v3#A2.SS7)
motivates checking a Runge–Kutta discretization. The [archive](https://github.com/LouisSerrano/zebra)
has 30 retained frames. We observed that a uniform 2000-step grid with
linear interpolation to 30 outputs better matched the old data than
an exact-time continuous propagator. This is an empirical library
hypothesis, **not** a verified description of the authors' code.
The test with known initial states and parameters on 12 historical
trajectories (stride 100) gave mean relative field error 6.36e−7
versus 2.42e−5. It used information unavailable in deployment.

To separate changes in propagation from changes in excitation, let
J and K be the current linearizations of the measured and hidden
responses with respect to all fitted parameters. Let d and e be the
predicted external and internal changes due to the new propagation
law. The identifiable innovation is

$$
 d_\perp=(I-JJ^+)d,\qquad e_\perp=e-KJ^+d.
$$

At a residual r, for a coefficient s the minimum-norm nuisance
refit is $J^+(r-sd)$. Consequently the held response is the old
prediction plus $KJ^+r+s e_\perp$. The corresponding profiled
least-squares objective is $\|(I-JJ^+)r-sd_\perp\|^2$.
A nonzero $d_\perp$ makes the scalar perturbation identifiable in
this local model. With perturbation radius $\epsilon$ the variation
of the estimated s is bounded by $\epsilon/\|d_\perp\|$ for the
unregularized optimum. Variation of an action along a hidden unit
vector v is consequently bounded by
$\epsilon |v^T e_\perp|/\|d_\perp\|$ for that term alone.
Unknown directions in the kernel of J can still move the response
if they are outside the kernel of K. In that case a minimum norm
choice is an assumption. The bound does not address that ambiguity.

[Implementation](dispersion.py) on all 1200 historical trajectories.
Only the 75 selected measurements are used per episode. Each value
is mean spatial RMSE divided by mean spatial RMS of the target,
multiplied by one million. Smaller is better. The fitted coefficient
uses a positive ridge and clipping in [0,1.3]. It is a scalar
least-squares fit for each episode, not a trained neural network.

|Method|Long|Short|
|---|---:|---:|
|Beam plus split|28.870|20.824|
|Refit only|26.939|20.264|
|Refit plus unprojected discrepancy|29.375|22.964|
|Projected discrepancy, fixed s = 1|0.833|1.045|
|Projected discrepancy, estimated s|0.878|1.215|

The median fractions of the exterior discrepancy energy remaining
after projection were .474 and .233, respectively. The learned
coefficient was distinguishable even on short windows. Supplying the
correct coefficient gave the stronger result. That control remains
a mandatory rival. This family alone would be an inadequate test of
a learned operator. The near-exact solver also makes percentage gains
relative to the solver numerically sensitive.

### Supplemental deployment rule

[Code](supplement.py) uses only the unchanged output of the shared
front end. Keep all original routes and scores. In a second bank try
the beam on nonthermal fits above 1e−7 if the original label accepts
the damped chart, its profile is at most .5 below the best
variable medium or exceeds it, or its residual is below .012.
Use the further split and wider search only when still unresolved
and the original route accepted the chart, the profile gap above
the best variable medium exceeds two, or the refined residual is
below .03. Accept a revised route to the damped solver only at
residual below 1e−7. All participants with access to its estimate
also have access to the fixed clock and the entire alternative bank.
This stage uses no responses from H22, H23 or H24.

~~~sh
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.beam WORK OUT "$mode"
    python -Bm transfer24.supplement OUT "$mode" MATCHING_FRONT_MANIFEST_HASH
done
python -Bm transfer24.split WORK OUT
python -Bm transfer24.dispersion WORK OUT
python -Bm unittest transfer24.test_recovery
~~~
