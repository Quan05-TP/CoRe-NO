# Risk descent for a signed spatial response

[Model](select68.py) · [acquisition](layer68.py) · [criteria](CONTRACT68.md)

Work in the subspace of centered 4 × 4 patches with $\langle v,w\rangle=v^\top w/16$ and the corresponding norm. For a fixed purchased packet, fix the H53 anchor $a$ and a positive width $s$. The input, width and anchor remain fixed during this argument. Consider the conditional risk
$$
F(b)=E\sqrt{\|Y-b\|^2+s^2}.
$$
Let $r=\sqrt{\|Y-a\|^2+s^2}$, $g=E[(Y-a)/r]$, $k=E[1/r]$, with all expectations conditional on that packet. Assume $E\|Y\|<\infty$. The conditional response distribution can have a point mass at zero. The gradient in this inner product is $-g$. The width keeps differentiation valid at an atom.

For any update $d$, concavity of the square root and expansion about $r^2$ give
$$
F(a+d)-F(a)\le -\langle g,d\rangle+\tfrac12 k\|d\|^2.
$$
Thus there is a guaranteed direction of improvement under correct conditional moments even for an update orthogonal to the anchor. For any orthogonal projection $P$ and $Q=I-P$, use $d=\alpha Pg/k+\beta Qg/k$. The decrease is at least
$$
\frac{\alpha(2-\alpha)\|Pg\|^2+\beta(2-\beta)\|Qg\|^2}{2k}.
$$
The two terms are nonnegative for steps in $[0,2]$. If $Pg=0$ a predictor restricted to the range of $P$ has no first-order improvement. Convexity makes $a$ a minimizer in that affine subspace. When $Qg\ne 0$, a full update can still help. This is a reason to compare the radial and free directions in the experiment.

## A checkable conditional statement

For estimates $\hat g,\hat k$ with error bounds $\|\hat g-g\|\le e$ and $k\le\hat k+u$, the unsmoothed conditional norm decreases by at least

$$
\langle\hat g,d\rangle-\tfrac12\hat k\|d\|^2-e\|d\|-\tfrac12u\|d\|^2-s.
$$

This follows by Cauchy–Schwarz and $0\le F(b)-E\|Y-b\|\le s$. When the last expression is negative it provides no evidence of improvement. Without externally justified error bounds, using a neural output for this check does not provide a certificate. For the unsmoothed loss itself, an atom at the anchor contributes $P(Y=a)\|d\|$ to the directional derivative. An orthogonal imbalance of smaller magnitude need not justify moving.

[ScoreField](select68.py) uses two nonconstant cosine directions and their orthogonal complement. It predicts the vector and $sk$, both bounded. Squared score loss and a soft binary cross-entropy for $s/r$ target these conditional moments if optimized separately with adequate capacity at a fixed anchor. The actual multi-objective network couples these losses with response and diagnostic losses. It clips the predicted reciprocal curvature, predicts step multipliers and fits to synthetic data. These choices and transfer to another system invalidate an unconditional guarantee. The exact bound describes what to verify. The primary endpoint remains the realized unsmoothed error, including constant and zero samples.

## Interpreting the purchase score

Sort seven losses including the flat reference. Each consecutive interval assigns its length to the set of actions whose losses are at or below its left end. For any action the total length containing it is the maximum loss minus its loss. Subtracting the analogous reference length therefore yields the realized benefit. Zero-width ties have no effect. The training measure integrates interval lengths conditional on a pilot, with the stratum of the synthetic example included in the event. At the population optimum the conditional probability of a stratum is proportional to its probability times its mean width. Conditional on the stratum, the expected benefit in the normalized measure is the ratio of the mean benefit to the mean width. The width-weighted squared auxiliary loss has the same conditional target on positive-width strata. Terms below the numerical width floor can be perturbed by clamping. A completely zero-width stratum teaches no action ranking.

The worst 15% mixture can replace part of this size-biased stratum mass after an action is fixed. Its optimum is found separately for each candidate by moving that fraction to the least favorable conditional utility. The action maximizes this lower utility. The targets are defined relative to the flat comparator, with a conditional normalization. They do not directly estimate the raw worst absolute loss over physical laws. [Acquisition theory](LAGS68.md) explains why a single conditional Gaussian with pilot-independent covariance cannot alone justify adapting the layout within a record.
