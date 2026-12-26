# What the development runs can and cannot predict

[Training settings](pilots/fits.csv) · [Direct readings](pilots/diagnostics.csv)
· [Exterior inversion](pilots/paths.csv) · [Actions](pilots/action.csv)
· [Rebuild](screen.py) · [Checks](checks.py)

The starting point is the [H31 result](../resolve31/RESULTS.md).
Losing to equal-access Inward while beating Trace makes a better
acoustic interpolation insufficient. In particular, successful prediction
at the next exterior site need not identify an interior continuation.
Our [lag study](../signal37/README.md) gives one mathematical reason
this can happen. We want observations to determine the action on the
unseen sites even when the underlying field equation is unresolved.

## Screens

These are 76 exploratory fits on one laptop GPU and **one seed**.
All five released assessments H27 to H31 were available. There are
12,768 historical rows and 56 simulated Check strata of 320 rows
each, plus 12 more Check strata under the extension. No H36 or H38
assessment arrays enter here. Only the diagnostic panels identified in
[screen](screen.py) are tabulated. Each fit uses the common AdamW
path, 32 quartets from each of three banks, two readouts at 8,192 steps
or the last complete 256-step checkpoint within 34 training seconds.
A reader with a slow initialization can have substantially fewer
updates at the time limit. Draws agree within each screen. No selection
on a simulation test is equivalent to held real-world performance.

* **screen** uses the H36 simulation bank and 25 readers.
* **shared** and **capped** replace one fifth of the drawing distribution
  by rescaled older pairs from the [listed families](share.py), with
  and without a joint scale limit respectively in the order capped,
  shared. These are dependent, relabeled examples. Rows from those
  families are excluded from the released diagnostics for these fits.
  Both exercises measure exposure to familiar simulators.
* **more** uses only simulation training, adding 55,296 quartets each
  of filtered image arrivals and translating layered textures. No
  historical truth is supplied. This is the bank used in the trial.
  The extra physics is given to **every** trained method.

Skill is 100 times one minus the ratio of mean spatial RMS to mean
zero-change RMS. Larger values are better, zero is persistence. The
Room column below is the mean of Check stratum skills, **not** a
SpaDenRIR assessment. The rest are historical single panels. Fixed steps.

|Bank and reader|Devito|Overthrust|Mantle 1|Mantle 2|Cube|Roll V|Room|
|---|---:|---:|---:|---:|---:|---:|---:|
|screen Chart|18.65|5.35|−4.84|−22.33|−0.91|10.46|8.89|
|shared Chart|18.41|4.11|44.27|−17.21|−1.78|10.18|7.97|
|capped Chart|17.53|4.12|44.41|−15.62|−2.25|9.96|7.85|
|capped Cone|14.47|4.91|43.60|−45.36|4.77|7.93|9.26|
|more Chart|15.17|5.71|−4.97|−25.11|−3.06|11.18|8.95|
|more Conv|10.44|2.89|−5.78|−17.12|−3.18|7.66|3.95|
|more Cone|19.55|6.39|−0.08|−30.78|4.29|9.34|10.69|
|more Window|20.15|5.64|−5.31|−30.73|3.39|8.74|10.72|
|more WindowAffine|22.08|5.51|−3.69|−29.49|3.71|8.09|10.91|

The apparent breakthrough on Mantle 1 depends on seeing older runs of
the same simulator and does not transfer even to Mantle 2. A moving
texture is closer to a thermal field than a free wave in some respects
but still gives poor priors on interior vertical velocity. An additional
scale head helps some absolute scores but increases the training cost.
WindowAffine tops the Devito 8,192-step screen. At 34 seconds the best
of these 24 is WindowNoGain with 15.45%. A single global ranking is
not justified by those comparisons.

## Mechanism tests before disclosure

1. Fit two quadratures of a Gaussian wave packet or moving increment
   to each exterior history. Use 8,192 initial candidates and keep 12.
   On 5,085 development rows, six continuous refinement steps never
   decrease penalized exterior fit. In the Devito subset that fit
   fraction increases from .788 to .931. Hidden skill increases from
   −17.82% to −8.03%, still negative. On Mantle 2 the packet fit
   improves from .682 to .916 while skill remains −112.09%. This is
   a counterexample to selecting an inverse by residual alone.
2. Withhold the eight latest edge measurements in two covariance
   experiments. The suffix can be predictable from the prefix in
   a law that gets interior propagation wrong. Use the external test
   as a covariate in the decision. It cannot supply interior labels.
3. Fit a local action on alternate 80-row blocks from simulated Checks.
   This is a **development approximation** with correlated blocks.
   In [action.csv](pilots/action.csv) Safe acts on a native prediction,
   without the Full step. Cone goes from −30.78% to −17.88% on
   Mantle 2 and from 19.55% to 18.91% on Devito. Even the best of 14
   readers and eight versions on Mantle 2, Conv Strict, has skill
   −1.93%. The formal experiment has separate simulation draws for
   each of the law, action and verification roles.
4. Cone is retained for its simple signed conditional map and
   performance on multiple diagnostics at a common cost. There is no
   development evidence of stable thermal supremacy. In particular
   the unconstrained basis rival is competitive in acoustics. The trial
   must allow both a negative transfer finding and a negative finding
   on the proposed explanation.

Use `development.assemble` on the five previously released roots in
order. In `screen`, pass the tuple of H35, H34, H33 and H32 simulation
folders to `run` with the pilot folder, then call `decisions` and
`exterior`. Finally run `collect` with that pilot folder and an output
folder. Use `python -m pulse38.checks` for the label-free tests.
The algebraic tests compare the incoming-wave solution with the dense
complex normal equations, check gradients and coordinate symmetries,
differentiate packet shapes, test masked causality and probe the dual
bound against feasible distributions.
