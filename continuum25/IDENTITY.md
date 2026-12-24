# What is actually identifiable along a depth path?

[Code](fibers.py) · [Operator](RESPONSE.md) · [Evidence from earlier trials](LINEAGE.md).
Two checks during training. No predictions or target data from the
H25 challenge enter either. The first is a global counterexample to
uniqueness for the network class. The second uses hidden labels on
familiar development examples and is deliberately ineligible for
the comparison.

## Same maps, different poles

Fix an orientation, side and transverse band. On the two temporal
quadratures the eight complex coefficients leaving the last learned
linear layer have form $W h$. Before the same scale exchange the five
values in depth are $A W h/2$, where $A_{dk}=z_k^d$ for $0\le d<5$
and the eight $z_k$ are learned complex propagation multipliers.

Choose constant controls for the multipliers and band exchange by
setting the final control weights to zero and leaving nonzero biases.
Select two disjoint sets of poles $z$ and $v$ within the parameter
range. Each set has at least five distinct members. Both matrices
$A$ and $B$ have rank five since a five-column Vandermonde minor
is invertible. For **every** $W$, choose $W'=B^\dagger A W$.
Then $BW'=AW$. Two real output rows for each complex coefficient
make this a feasible weight edit. Leave the static components and
the two band rotations unchanged. Every trace, action on every new
input direction and orientation now agrees, including the output
after transverse exchange, the confidence heads and the background.
The construction requires neither an unmeasured output nor the input
law. It proves non-injectivity even for supervised frozen responses
and even if every depth is labeled. It does **not** show that a
generic input-dependent pole map can be replaced by the same fixed
edit, or that the regularization never helps.

In the CPU double-precision test the largest differences across the
predicted strips, actions, view outputs and heads are 8.9e−16 or
smaller on 128 inputs per geometry. For random frozen actions the
largest discrepancy is 2.7e−15. The new matrices have maximum
condition numbers 1.77 and 1.96 across bands and walls. Relative
Frobenius distances of the Vandermonde matrices exceed .88. The two
parameter sets are not permutations of one another.

## How far can a short recurrence travel?

On the [development split](SCREEN.md), supply the *true* temporal
quadrature at depths 1 through 3 or 1 through 4, including increments
not available from the observation protocol. Fit a complex linear
recurrence to one record at a time. At order two, regress on the two
previous depths. A shared scalar recurrence pools two sides and four
orthogonal transverse bands. The full matrix variant allows mixing
between all bands, sharing weights between the two sides. Scale the
ridge .025 by average Gram diagonal, with a 1e−22 numerical floor.
Roll forward autonomously to depth 5. This favorable input experiment
gives neither a statistical bound nor a realizable prediction score.

Each skill is 100 times one minus the ratio of total squared complex
error to total squared signal at depth 5. The first energy column
gives the percent of strip energy in the selected temporal quadrature.
The second gives the percent of that energy in the transverse mean.
The last four columns use order two. Last known depth is in parentheses.

|Exposed task|Rows|Temporal|Mean|Shared (3)|Mix (3)|Shared (4)|Mix (4)|
|---|---:|---:|---:|---:|---:|---:|---:|
|Wave-Layer|128|43.86|50.46|−69.11|−114.38|42.19|3.41|
|Wave-Gauss|128|52.56|51.61|−104.19|−121.58|31.57|1.04|
|Plate|840|56.36|28.14|39.71|14.05|85.90|84.97|
|Pulse|1280|52.15|25.59|−5.24|−38.53|74.91|68.85|
|PulseSign|640|62.65|29.78|−65.11|−85.97|70.18|62.98|

PulseSign is half the difference within each matched sign pair.
Adjacent horizons condition on more of the response and have fewer
free-running steps. The improvement is not a pure estimate of an
extra sensor's utility. At three known depths the full order-two
matrix fits only two complex training rows per record with eight
coefficients per output. The fit is underdetermined. In particular
this is no general test against interactions across physical scales.
It shows why short autonomous rollouts and unrestricted fitted
coupling should face explicit long-distance and signed controls.

~~~sh
python -Bm continuum25.fibers verify
python -Bm continuum25.fibers WORK H24_ROOT
~~~
