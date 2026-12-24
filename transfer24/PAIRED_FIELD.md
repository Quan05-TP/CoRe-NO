# Learning from controlled histories

This experiment responds to the poor development results on the first
[128 simulated blocks](INTERVENTIONS.md). No weights from that study
were refit on its queries. The new [generator](intervene.py) uses a
different seed stream and generates four runs from each initial state.
The two widths have equal imposed energy and both signs are retained.
It creates 1536 fit blocks, 192 development blocks, 192 for algorithm
exploration and 256 independent final blocks. The smallest grids have
64 horizontal nodes and 20 intervals between walls. Every eighth fit
block has 96 horizontal nodes, as does half the final group. The other
half has 120. Warm-up times in the final set are fixed to a balanced
subset of the range represented in training. Initial states differ
even when these values recur. This is a resolution mixture shift in the
same family of dynamics, with a **simulated** intervention.

## What signal is learnable?

For a randomized sign write $(X,Y)$ for a current exterior trace and
target, and $(X',Y')$ for the unobserved trial with the opposite sign.
$P$ denotes conditional expectation of a function of the companion
trace given the current trace. Exchangeability makes $P$ self-adjoint
on the marginal law. The idealized squared-loss problem

$$
 \min_f E\|f(X)-Y\|^2+
 \frac{\lambda}{2} E\| f(X)-f(X')-Y+Y'\|^2
$$

has the equation

$$
 [I+\lambda(I-P)] f(x) =
 E[Y\mid X=x] + \lambda E[Y-Y'\mid X=x].
$$

To see this, vary $f$ by a test function $g$. The two terms from
the contrast residual paired with $g(X)-g(X')$ are equal by the sign
swap. As $\langle g,(I-P)g\rangle=E\|g(X)-g(X')\|^2/2$, the operator
is bounded below by the identity for nonnegative $\lambda$. There
is a unique population minimizer in $L^2$. This concerns a statistical
action, not a unique physical state. A constant between companions
does not identify a response. Even with measurable exterior differences,
an indistinguishable mixture of positive and negative propagation laws
can make the conditional contrast vanish. For squared error any
departure from $E[Y|X]$ costs exactly the squared norm of that departure
on the ordinary task. Gains on both losses require beating an imperfect
competitor. No unrestricted domination theorem follows.

## How to test it

[Two-sided controls](two_sided.py) predict the single history directly,
or decompose the training target into a symmetric center and an
antisymmetric contrast. [Paired field](paired_field.py) predicts a
four-increment strip, supervises the center and penalizes incorrect
signed differences on spatial subspaces at multiple temporal scales.
The smooth ordinary loss is closer to mean spatial RMSE. It differs
from the quadratic model above. Loss coefficients are set with
fit-split power only. Gradients are explicitly checked against finite
differences. All readers receive the very same two training histories
in order and see **one** arbitrary observation vector at prediction.
They cannot condition on perturbation sign, companion trace, lag,
width, solver configuration or trial index.

On a preliminary 896-block fit, 32 for model selection and another 32
for screening from the fit range, the short-array direct reader gave
17.46% pooled RMS skill and .03% contrast squared skill. The same
reader with a high contrast weight scored 11.29% and 9.39%. On long
the latter gave 6.81% and 11.88%. These differences motivate a joint
test. None of those numbers uses final blocks. Pooling RMS and averaging
per-window RMSE answer different questions. Report both.

~~~sh
python -Bm transfer24.intervene OUT 0 1 2176
python -Bm transfer24.intervene OUT receipt
python -Bm unittest transfer24.test_two_sided transfer24.test_paired_field
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.two_sided OUT "$mode" 896 4096 Direct Contrast Split Motion Odd
    python -Bm transfer24.paired_field OUT "$mode" 1536 4864 Direct Contrast Transfer Anchor Equal Flat Motion
done
~~~
