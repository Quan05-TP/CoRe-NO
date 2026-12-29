# What do the common observations reveal about a good design?

[Four-layout ceiling](SCALE_SCREEN.md) · [All 1,728 results](report/branch/observations.csv) ·
[All 576 aggregates](report/branch/summary.csv) · [Evidence](report/branch/costs.json)

This is an out-of-fold diagnostic on the **previously scored** CUT data.
It explores which observations might help and uses the labels of other
groups or other panels to fit policies. The reader weights are frozen,
and the policy fits use different amounts of CPU time. It cannot count
as a new blind test or an equal-compute superiority result.

## Measurements and controls

For each of the three gaps and four candidate actions the terminal
packet is the same 75 observations used in the clean experiment.
The intersection is 18 readings (nine positions at −2 and 0).

* Direct locks both decisions after these 18 readings.
* Space first chooses tight versus wide. Purchase 32 further values
  at the same two times. Choose and buy 25 at either −1 or −4.
* Time first buys nine values at either −1 or −4. After seeing these,
  pick and buy 16 more sites at all three times, for 48 further values.

[The ledger](sequential.py) charges each location and time once,
blocks unpaid values and reconstructs the ordered original packet.
[Tests](test_branch.py) cover all four paths, both routes and three
gaps, including replacing all unpurchased values by NaN. The stored
loss tables are used to replay actions on each seed. A policy receives
only purchased values, relative geometry and sampling times.

There are four policies per order. Simple estimates a constant, power
uses four statistics of the ratio of the temporal change to the level
dispersion, ridge adds spatial roughness, amplitude, moments and cross
terms, and kernels adds a frozen random Fourier expansion. For each
reader and training clock the training response averages the four seed
losses. For the two-stage designs the critic for the first decision fits
differences in final loss after holding out the inner groups from the
second-stage policy fit. The loss contrasts use a shared observable
scale with clipping. The first decision never sees second-stage values.
Regressor and policy details are in [branch_probe.py](branch_probe.py).

In group, fit a separate rule within each panel using four folds of
trajectories (Wave), coefficient pairs (Rolls), parameter files (Plume)
or row across gases (Gas). In transfer, fit on the other three panels
without fitting on the evaluation panel. Exposure during earlier method
development still matters. Neither the rows nor the fitted methods
are 1,728 independent experiments.

## The cost of using the wrong mix of actions

Let R be the policy risk, B the best fixed action after averaging the
four reader seeds and U the risk from randomly assigning actions with
the policy's empirical frequencies. Compute these separately per panel
and gap. The exact identity

    R − B = (U − B) − (U − R)

separates the penalty for assigning a fraction of windows to weaker
actions from what was gained by matching actions to the right windows.
U is exact in expectation. No Monte Carlo permutation error enters
this identity. A positive matching term alone cannot show a net benefit.
The best fixed comparator uses the evaluation outcomes at the aggregate
level. It has no access to individual window labels when assigning actions.

|Training split|Reader budget|Wins overall|Wins at 14|Mean gain vs fixed, 14|Mean gain vs matched random, 14|
|---|---|---:|---:|---:|---:|
|Group|Time|2/36|5/36|−0.125%|+0.235%|
|Group|Updates|1/36|4/36|−0.103%|+0.235%|
|Transfer|Time|0/36|0/36|−0.987%|+0.011%|
|Transfer|Updates|0/36|0/36|−1.070%|−0.064%|

Every win count covers all three readers, three routes and four
policies. The last two columns average the 27 nonconstant procedures.
Each gain is calculated after averaging panel risks equally. A policy
must beat the best fixed action on that macro to count as a win.

Under transfer, at **all gaps together** all 27 nonconstant procedures
at each budget improve on matched random by 2.135% and 2.113% on average.
The corresponding gaps to fixed are −0.833% and −0.861%. At gap 14
the time-budget matching term is 0.000109 risk units against a 0.009621
penalty. Matching appears to break down where it would be most useful.
A powerful reader and a window-wise oracle ceiling can coexist with no
measurable transfer advantage from these policies. These tests do not
establish a ceiling for every possible function of the purchased values.

Run from the checkout after generating the repeated checkpoints. Use
one BLAS/OpenMP thread. Keep CPU timings for each probe, including the
policy fits over the precomputed folds. Each probe uses both clocks. No probe settings were
chosen using the new [scale cohorts](SCALE_TEST.md).

```sh
python -m reach53.branch_responses CACHE REPEATS DATA cuda
python -m reach53.branch_probe CACHE DATA CACHE/study ridge,power,simple,kernels 012 01
python -m reach53.branch_report CACHE REPORT
python -m unittest reach53.test_branch
```
