# Evaluation of propagation into a permanently unmeasured region

* [Question, three-step operator and risk guarantee](PATH.md)
* [Independent data and unit counts](RESERVE.md)
* [Prospective contest and locked estimator](LOCK.md)
* [Replay and secondary decisions](SCORE.md)
* [Development results and failure cases](DEVELOPMENT.md)
* [Latest-packet ablation](PACKET.md) and [dual metric](DUAL.md)

## Can a map estimated *before* a wave arrives use the measured innovation?

[Implementation](transport.py) · [Tests](test_transport.py) ·
[Development driver](historical.py)

This is a prospective mechanism diagnostic on **historical** benchmarks.
It is independent of the [main test](../observatory/h22/PROTOCOL.md).
The separate code, predictions and results here cannot select or replace
any model in that test.

Predict the same signed field using the same 75 readings. First use
all strictly earlier observations U (59 or 55 values). Compute the
expected latest changes m(U), the interior forecast a(U), and the
entire conditional linear map K(U). Freeze all those quantities before
reading the last 16 or 20 values. Now compare each new reading with
the actual, previously seen value at that site at time −1. Let V be
this vector of changes. Apply

$$
 F(U,V)=a(U)+K(U)(V-m(U)).
$$

Learning which way an innovation will move the interior is different
from regressing the scalar value of a new measurement. Here one may
replace V and ask how **the same operator** transports the change in
signed phase and scale. No full history, including the contemporary
readings, can enter a hidden layer deciding K. In particular learning
a phase from the latest frame and retroactively using it as a prediction
of that frame would invalidate this test.

Each view of K is a combination of rank-one maps with fixed input
and output directions, multiplied by coefficients predicted on U.
An observation-dependent convex combination links ordinary rotations
and vertical sign-changing reflections. One shared set of directions
produces all 500 auxiliary receiver changes. No learned offset enters
the linear change. The nonlinear alternative adds a rank-limited
quadratic function of the same innovation. The original future
central region at t=1,2 stays entirely unavailable, including during
the earlier readout.

The linear reference for m is the regularised projection of the
new packet on earlier centered readings fitted to the simulation
populations. The network predicts a correction to this reference.
Only the old observations determine its forward normalization.
The implementation takes a centered, standardized trace, recomputes
the units from the prefix and restores the output scale. These steps
commute with additive shifts and positive rescaling above the numerical
floors. At finite precision and very small signals this identity can
fail. Tests include missing packets replaced by NaNs, arbitrary
changes of other rows, affine dependence on the packet, agreement
with the prior at zero innovation, quadratic degree and derivatives.
The earlier output is an *offline* split of a fixed layout.
It is not the early output of an adaptive policy that can depend on
the most recent observations.

### What can be identified?

Consider an arbitrary orthonormal real set of receiver coordinates L.
For example take the real and imaginary parts of the four-increment
harmonics on a depth ray, or a normalized contrast of two nested
temperature squares. Suppose conditionally on U the centered,
finite-variance innovation and target are
$e=V-E[V\mid U]$ and $z=LY-E[LY\mid U]$. Let

$$
 C=E[ee^\top\mid U],\quad J=E[ze^\top\mid U],\quad
 G=E[zz^\top\mid U],\quad K_*=J C^\dagger .
$$

If $Cv=0$, then $v^\top e=0$ almost surely and $Jv=0$. Hence for
every matrix K fixed before the latest readings,

$$
 E[\|z-Ke\|^2\mid U]=
 \operatorname{tr}G-\operatorname{tr}(JC^\dagger J^\top)
 +\|(K-K_*)C^{1/2}\|_F^2 .
$$

This follows by expanding the square and using $K_* C=J$.
$K_* e$ is identified from these conditional moments. K outside
the measured subspace is arbitrary. For any fixed coordinate u,
the exact fraction of the conditional variance of $u^\top z$
recoverable by the best affine response to V is

$$
 \frac{u^\top J C^\dagger J^\top u}{u^\top G u}.
$$

A zero denominator means that no uncertainty remains in that coordinate.
One can optimize the quotient by whitening on the support of G.
A covariance equality under one law need not hold for another. The
unknown conditional distribution, nonlinearity and scarce repeated
contexts are precisely the difficulties. Zero recoverable *linear*
variance leaves nonlinear recovery possible. Neither this formula nor
a low external error is a certificate for an individual forecast. The
primary metric in the broader study is mean vector RMSE. Squared
loss identities do not establish its optimum.

### Measured sign and amplitude

Hold the prefix predictions fixed at deployment. Denote the selected
revision by b. For a fixed sample with reference y the paired squared
losses of actions $a+b$ and $a-b$ satisfy

$$
 \|y-a+b\|^2-\|y-a-b\|^2 = 4\langle y-a,b\rangle .
$$

The difference gives the signed alignment, while their mean minus
the prefix loss gives the cost $\|b\|^2$. A good direction can be
over-amplified and do harm. Report both signed alternatives with
their actual RMSE. Positive improvement over a frozen old estimate
does not establish stronger performance than a reader that sees all
75 scalars without this constraint.

### Controls and scope

* Predict uses just the old estimate. Full is a direct neural decoder
  on every reading, including the latest packet.
* Transport is the affine model. Curved learns a centered squared feature
  in addition. Stationary removes input-specific gain per direction
  while keeping the symmetry weights. NoLaw removes both prefix and
  exterior losses. Inferred keeps a fixed extrapolator for the packet.
* Scramble applies the sensor changes according to a fixed permutation
  before propagating them. Since the directions are trainable, this
  tests inductive bias, not whether a permutation is learnable.
* As in the [earlier screens](../observatory/h22/SHARE.md), use 2,304
  updates, batch size 128, seed 929419, the reduced 16 sources and
  the **original** crossed training files. Keep both the equal-step
  snapshot and the validation-selected one. Report the full list of
  historical tasks. Compute for equal steps varies. These exploratory
  estimates do not establish equal-time superiority. No answer or
  score from an ongoing trial is used.

~~~sh
python -Bm unittest assay23.test_transport
python -Bu -m assay23.historical SIM BLOCKS long.jsonl Twelve Transport,Full,Curved,Predict,Stationary,NoLaw,Scramble,Inferred 929419
python -Bu -m assay23.historical SIM BLOCKS short.jsonl Thermal1Now Transport,Full,Curved,Predict,Stationary,NoLaw,Scramble,Inferred 929419
~~~
