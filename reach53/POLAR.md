# Does any signed spatial direction have positive recovery value?

This is a development study. It changes the [ray decision](FRONTIER_METHOD.md), which tested one preselected proposal, to estimate the first variation across every direction at once. The earlier [history correction](LINEAGE.md) applies. No decision below tests general uniqueness or mathematical observability of a PDE.

## Pointwise risk

Let $X$ be the unequally spaced exterior readings and the actual measurement geometry. The centered last increment $Y$ belongs to the 15-dimensional zero-mean subspace of a 4 by 4 patch. Use the RMS inner product $\langle u,v\rangle_r = u^\top v/16$ and write $|u|_r$ for its norm. With finite conditional first moment, define

$$
R_x(z)=E[|Y-z|_r\mid X=x],\quad
g(x)=E[\mathbf{1}_{Y\ne0}Y/|Y|_r\mid X=x],\qquad
p(x)=P(Y=0\mid X=x).
$$

The sign is zero by convention at the origin. For a unit vector $v$, the one-sided directional derivative of the conditional risk at zero is

$$
 R'_x(0;v)=p(x)-\langle g(x),v\rangle_r.
$$

Each difference quotient is bounded in absolute value by one, so dominated convergence justifies taking the derivative through the expectation. The nonzero observations give the negative inner product, while the zero observations give one. Convexity of the norm then implies

* Zero is a conditional spatial median exactly when $|g|_r\le p$.
* A strictly improving direction exists exactly when $|g|_r>p$. Its steepest unit direction is $g/|g|_r$.
* Suppose the estimated margin $\langle\hat g,v\rangle_r-\hat p$ exceeds the sum $|\hat g-g|_r+|\hat p-p|$. A sufficiently short step along $v$ then strictly improves the true conditional risk. This sufficient condition follows from Cauchy–Schwarz. The unknown estimation errors preclude an empirical guarantee from a positive fitted margin alone.

A zero spatial median can arise from equally plausible opposite signs even when the physical dynamics are deterministic. Conversely, a nonzero median does not mean that the true field is identifiable. No positive derivative statement at zero certifies an arbitrary step length. The estimated norm can exceed one in a finite regressor.

## Experiment

[Polar](polar.py) regresses the unit spatial sign with squared error and the zero indicator by log loss. Learned features receive 75 measurements, their relative layout and timing. The predicted field changes sign with the input and shares weights across eight chart orientations. The model adds a separately predicted mean after choosing the spatial variation. It can turn away from the estimated steepest direction, using the transverse part of a direct prediction only within the estimated descent cone. It predicts a nonnegative step proportional to the positive part of the fitted margin. It learns the direction, step and direct estimates jointly, so its fitted heads need not be the calibrated population estimands. The zero-mass head refers to an exact atom. It does not by itself declare near-zero targets to be noise.

[Tests](test_polar.py) compare the directional calculation with the exact per-example subgradient, include an atom at constant nonzero increments, exercise signed scaling and check the estimated descent cone. [Run](polar_fit.py) one process per slot after [gain55a](MEDIUM.md), using the same training bank, seed list, 50-second and 12,288-update checkpoints and fixed Even acquisition as Shell. Use the [registered Frontier score definition](FRONTIER_TEST.md) for the gap and family weights. The 12 experimental arms and four common references are development comparisons on already released trajectories. The deployment bound is an estimand. A positive result still requires an untouched cohort, cost accounting and paired intervals.


## What happened

In eight paired runs on the previously released panels, the respective macro errors at gap 14 were as follows. Each reader has the same [source mix and clocks](MEDIUM.md). The entries are ordered by the time-budget result within this selection. The table and linked files include the named Polar method regardless of the rank of a wider variant.

| Reader | 50 seconds | 12,288 updates |
| --- | ---: | ---: |
| PolarWide | 0.962542 | 0.965997 |
| SignedMLP | 0.962544 | 0.966320 |
| PolarSlope | 0.962877 | 0.966656 |
| Polar | 0.963061 | 0.966832 |
| Joint | 0.963068 | 0.966512 |
| SelfScale | 0.963143 | 0.967465 |

Polar lost to SignedMLP on both clocks. The wider model nearly tied SignedMLP under the time limit. At this distance PolarWide reduced error on Maze and Plume relative to SignedMLP without beating zero on either. SelfScale still led both of them on Jump and Scatter. The wider variant changes representation capacity and its training speed. Its aggregate result alone cannot identify an effect of the directional loss.

[All 16 models](report/disjoint/polar55a/scores.csv) · [128 optimizer paths](report/disjoint/polar55a/paths.csv) · [Receipts](report/disjoint/polar55a/summary.json)
