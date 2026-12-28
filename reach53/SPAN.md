# When can a longer history help?

A post-lock **development diagnostic**, not an amendment to H53. [Earlier
results](DIRECTION.md) suggested that even the best choice of a pair of
additional sites had little room to improve smoke at the largest gap.
Test a different budget allocation on the older, already inspected cohort.
Do not mix the fixed-layout, site-choice and time-choice contests.

## Decision problem and estimand

At one location and fixed geometry collect frames 0 and -1 at 25 stations.
Let $X$ include these 50 scalars, sample times, positions and target query.
A policy chooses the age of one additional frame from 2 to 6. Only that
frame is read. This is a static retrospective query. The total is 75 for
every full policy. The same reader sees both recent frames, the purchased
frame, and the elapsed gaps. Let $L_a$ be its actual error on that realization
after purchasing delay $a$, with 0.8 weight on the centered norm and 0.2 on
the full norm. Write $\bar L= \sum_a L_a/5$. For **any** finite positive
scale $s(X)$ measurable at decision time, define

$$
 Z_a=(\bar L-L_a)/s(X),\qquad
 V_a(X)=E[Z_a\mid X].
$$

If the second moments exist, vector squared loss for centered scores learns
these conditional means in the population limit over all such predictors.
Their maximizing index minimizes the conditional expected physical cost.
A factor 8 used for training rescales all scores equally. Let $b$ maximize
a learned estimate $\hat V$ and $a^\star$ maximize the true $V$. Subtract
the two expected costs and insert the fitted scores. By the ordering at
$b$, the middle term is nonpositive. Hence the conditional excess is bounded by

$$
 0\le E[L_b-L_{a^\star}\mid X]
 \le 2s(X)\|\hat V(X)-V(X)\|_\infty .
$$

When the gap between first and second values exceeds twice the uniform
error, that decision is exact. Under a shift from source to target, by
the triangle inequality the right-hand norm can be bounded by the sum of
source estimation error and the difference of the two conditional value
functions where both are defined. No constraint on the latter follows
from observing the external marginal alone. A small risk gap can make
action accuracy unstable even with accurate reconstruction. The statement
is for the per-window mixed cost, not ratios across an unobserved mixture
of domains or exact calibration on new systems.

A label-dependent normalizer can reverse the ordering. Take three equally
likely hidden states at an identical $X$, and action costs $(1,0)$, $(1,0)$,
$(0,4)$. The first action has mean cost $2/3$ and the second $4/3$. The
second one wins more frequently. Normalization by each realized row mean
also selects the second action. Huber regression, clipping or win
classification generally have other population optima. This distinction
motivates the experiment without changing the earlier locked policies.

## Matched study

The [source](span_source.py) uses 1,572,864 training windows, balanced
between analytical and numerical draws. Each reader receives the same
random delay per window. A second bank per slot of 294,912 draws (32 blocks × 6 layouts × 2 generators × 128 fields × 6 windows)
provides all five paired action losses to the selectors. The scale is
the larger of exterior recent RMS change, 8% of the standard deviation of
the two recent records and 0.0001. Realizations with nearly constant
exterior readings can still cause large normalized losses. The scale is
never based on a future observation or a target. Measure the same
minibatch prefix and both clocks. Six readers at 85 seconds and 16,384
updates, learning rate 0.00093. Seven selectors on each frozen History
checkpoint at 24 seconds and 8,192 updates, learning rate 0.00054. No
additional learning-rate search. Eight training seeds, batch size 128.
The local pilot was used for development and checks.

Compare History with no earlier information (Recent), two projection
groups (Separate), assumed equal intervals (Clockless), removed interaction
path (Signed), and a dense antisymmetrized network (Trunk). Selectors
include conditional cost reduction (Value), robust versions (Robust and
Fraction), win prediction (Samples and Confidence), direct readout (Linear),
metadata without signal (OnlyClock), the best source training delay by
geometry (Fixed), all five constant choices, and exact uniform averaging.
Hindsight uses labels for a separate bound per metric. The selector is
trained on History only. Applying the same choice to other readers is a
swap diagnostic. See [code](span_fit.py) and [information tests](test_span.py).

The earlier 20+20+20 pressure and smoke episodes end at the seventh frame
of their short development archive. No H53 held response is used here.
Report per-panel, pitch and distance scores. Exploratory findings require
a new independent test.
