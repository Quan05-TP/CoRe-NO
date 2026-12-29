# Exterior consistency and recovery in the interior

[Exterior measurements](report/branch/directions.csv) ·
[Acquisition results](report/branch/timing.csv) ·
[Protocol for the cost catalogue](BRANCH.md)

This diagnostic changes only the time of the last 25 purchases. It uses the
previously scored CUT data. For each of two fixed spacings and three gaps,
the common 50 values are the two 25-site snapshots at −2 and 0. Past buys
−4, Mid buys −1. The three readers have the same two possible terminal
packets. Use their paired losses on all four seeds. The grouping and
whole-panel exclusions follow the earlier decision diagnostic. No result
here is a prospective test or an equal-compute comparison.

## What a side can tell us about another side

On each inner edge take the two central points. Fit temporal secants
from spatial derivatives of the midpoint average of the two measured
frames. The tangential stencil uses the nonuniform distances. The
radial difference uses the back row. Candidate velocity patterns are
a common vector, radial motion or a trace-free linear map applied to
the unit radial vector. These are local kinematic approximations.
The common vector is the negative of a drift velocity in a passive
transport model. On wave pressure it need not be a physical velocity.

For each side solve a ridge fit to six secants on the **other three**
sides. Predict two omitted secants using the spatial gradients on their
own side. The two omitted differences do not enter the least-squares
system. Gradients and secants are in common standardized units, and
the penalty uses the trace of the input Gram matrix plus a numerical
floor. Standardization uses all 48 symmetric inputs. This is a check
of consistency of measured quantities, not prediction at unobserved
sites. The 25th site is available but unused by these stencils.
[Affine and omitted-response tests](test_velocity.py) verify the algebra.

At gap 14, wide spacing, the common-translation fit has the following
mean cosine and median ratio of joint held-out RMS to zero RMS. The
diagnostic pools eight predictions per window, each made by dropping its
own side. Different physical units and scales are deliberately retained.

|Panel and scale|Mean cosine|Median relative error|
|---|---:|---:|
|Wave 1|0.759|0.433|
|Wave 3|0.447|0.819|
|Wave 6|0.188|1.049|
|Rolls 1|−0.004|1.426|
|Rolls 5|−0.008|1.415|
|Rolls 20|−0.052|1.465|
|Plume 1|0.029|1.143|
|Gas 1|0.370|0.915|

## Does this help choose the next time?

Fit signed differences in the two actual losses, using the same paired
costs across policies. Features include the conditional residual and
direction scores, raw gradient scales, and normal and tangential signed
relationships. Labels from the evaluated panel are forbidden in the
whole-panel transfer diagnostic. The table at gap 14 averages across
the four panels, two spacings and three readers equally, and compares
to the lowest error constant within each cell. AUC uses the Past win
as the positive class. A positive gain would favor the fitted policy.

|Input|Time gain|Update gain|Time AUC|Update AUC|
|---|---:|---:|---:|---:|
|Constant from other panels|−0.894%|−1.070%|0.500|0.500|
|Rate only|−0.717%|−1.033%|0.497|0.488|
|Ordinary slopes and levels|−0.761%|−0.862%|0.506|0.505|
|Translation only|−0.525%|−0.679%|0.512|0.513|
|Kinematic measurements together|−0.525%|−0.684%|0.514|0.510|

The last row is 0.055% better than frequency-matched assignment at
equal time and 0.002% worse at equal updates. Even within a panel,
training on other groups gives −0.019% and −0.021% against the
best constant for this row. A predictable exterior signal is
insufficient evidence for a beneficial action.

```sh
python -m reach53.velocity_probe CACHE DATA REPORT
python -m unittest reach53.test_velocity
```

CACHE and DATA are the paired response archive and old CUT panel path
specified in [BRANCH](BRANCH.md). This analysis characterizes the selection
problem. It does not modify the [frozen two-time test](FORK_TEST.md).
