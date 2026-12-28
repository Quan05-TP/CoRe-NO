# What can another 27 readings actually change?

The primary and [time](SPAN_TEST.md) experiments are locked. This separate
study changes the acquisition problem and cannot replace either result.
It asks whether signed propagation across an unobserved gap is improved
by deciding *which measurement block* to buy. A model can react strongly
to a new reading and still move farther away from the truth.

## A decomposition for a finite intervention

Use the same loss for scoring and measuring a decision. Let C subtract
the 16-point mean, and set

$$
 L(e) = 0.8\|Ce\|_2/4+0.2\|e\|_2/4 .
$$

For an unobserved target Y, public readings X and a frozen reconstruction
rule, let e be Y minus the base prediction at X. For acquisition a let
$d_a$ be the difference between the updated prediction and that base.
Take $g$ to be a subgradient of L at e, using zero for any vanishing
Euclidean norm term. Define

$$
 A_a = \langle g,d_a\rangle,\quad
 B_a = L(e-d_a)-L(e)+A_a,\quad G_a=A_a-B_a.
$$

Convexity gives $B_a\ge 0$. The triangle inequality and
$|A_a|\le L(d_a)$ give $B_a\le 2L(d_a)$. The identity is exact even for
a zero residual. Expected alignment alone neglects both turning and
overshooting. The two conditional moments needed for
$E[G_a\mid X]$ have a common baseline. Center each across actions and
normalize by the same positive scale computed solely from X. This
preserves the optimal action. At deployment the score heads use only X
and metadata. A simulator with every action available provides all
losses and predictions during training. The conditional moments cannot
be inferred without assumptions on that joint distribution.

The [learned decision](array_bend.py) **Bend** minimizes equally
weighted error on the score difference and the average squared error of
the two terms. It scores a block by the estimated alignment minus the
estimated convex remainder. Minimizing mean square error on direct
improvement (**Gain**) has the same population decision for unrestricted
regressors. The claim under test is finite-sample transfer. There is no
universal order. For example, with a known residual equal to a unit
constant, two candidate updates equal to 0.9 and 2.2 times that constant
have values 0.1 and 1.2 times the initial loss after purchase. Movement
and linear improvement favor the larger change. Net utility chooses
the smaller one. Identifying a disturbance is insufficient to identify
a beneficial correction.

## What the models see

The [plan](array_plan.py) reads 16 fixed exterior points at three times.
At distances 4, 8 and 14, every option costs exactly 27 more distinct
point-time readings and respects the same excluded central region.
The Back option reproduces the original 25 stations at the three times.
Alternatives include normal and tangential differences, wider coverage,
corners, earlier histories and four directional groups. Fourteen choices
are available. The competing decisions all see the same 48 readings.
The [reader](array_reader.py) receives those, the 27 selected values and
the physical spacetime coordinates encoded by a public action. The
station ordering, canonical charts, angle sorting and return to the
target grid are deterministic. The shared state is scale-normalized
using only the first 48. Extremely small exterior energy caps scaling.
A history-only prediction and an updated prediction use the same
signed encoder. The loss on the base prediction has weight 0.35 during
Update training. A gain target is defined relative to a model output,
without treating this output as the true conditional mean.

Compare eight readers and eight learned selectors, the best source
fixed per gap, all 14 constant choices, uniform risk and privileged
hindsight. Silent sees only 48. Direct removes base supervision. Norm
may change a positive scalar only. Affine allows conditional gains with
no explicit signed product cue. Its normalization remains data-dependent.
Compare no cross product, uniform voting and a dense antisymmetric
decoder. Selectors use Update and Direct separately, with paired
clocks for each. Fit charges include source action enumeration.

## Training

Use eight A800 lanes, one training seed per GPU, batch 128. The
[training driver](array_fit.py) mixes 786,432 analytic with 786,432
numerical windows from new synthetic fields. Each reader observes one
random extra block per example, with identical draws between readers.
The two clocks are 95 s and 16,384 updates with learning rate 0.00093.
Each selector receives 147,456 new windows with every paired outcome
under its designated reader. Use 27 s and 8,192 updates at learning
rate 0.00054. Parameter counts and test-time costs can differ.
Responses are simultaneous signed changes only. No forecast claim.
The [tests](test_array.py) include the exact decomposition at nonsmooth
residuals, signs, data separation, geometry and gradients.

The development archive comes from the 60 previously inspected H52
trajectories. Run the older iterator in array_plan and pack the output
with keys PANEL_PITCH_GAP. The local file has SHA-256
`de4258ecca3729d0f6d4d2e63562104b6bcdff94c3697cb9ec407567a0c6617b`.
It is evaluated only after fitting. A separate independent cohort and
score rule are required for a transferable gain.
