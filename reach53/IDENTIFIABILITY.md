# Separate observation limits from estimator error

[Problem and studies](README.md) · [Wave witnesses](PULSES.md) · [Conditional direction](ORIGIN_METHOD.md) · [Triangle replay](TRANSPORT.md)

The claim at stake is whether a single rule can use an incomplete exterior history to infer the last spatial change of an unobserved patch, and can decide which optional observations reduce that error. The target is a centered 16-vector. The full vector matters as a separate guard against destroying the patch mean. We use an archive with multiple times already recorded. A decision can request older readings. This is retrospective acquisition, without future measurements, as opposed to physically installing a sensor in the past.

## What a negative result can establish

Write $X$ for a paid exterior packet, $Y$ for the centered response, and $L$ for the Euclidean norm divided by four. The measured panel risk divides the sum of residual norms by the sum of target norms. The denominator is independent of the method and action on the same test records.

For two worlds with the same packet and responses $y_1,y_2$, a shared point estimate $v$ obeys

$$
\tfrac12 L(y_1-v)+\tfrac12 L(y_2-v)\ \geq\ \tfrac12 L(y_1-y_2).
$$

Equality is achieved by any point on the line segment. If $y_2=-y_1$, predicting zero is already optimal under this equal mixture. Extra training cannot resolve the sign without changing the distribution or acquiring information. With noisy packets from two equally probable worlds having laws $P_1,P_2$, integrate the pointwise inequality against their common mass. This gives a lower bound $L(y_1-y_2)(1-\mathrm{TV}(P_1,P_2))/2$ on joint Bayes risk. The bound requires a specified probability law. A nearest-neighbor pair from a finite test set supplies neither total variation nor a lower bound for arbitrary predictors.

The [final-layout construction](WAVE_SUPPORT.md) exhibits exact observational equality, a uniquely revealing purchase and a pilot-dependent decoder under an explicit dictionary. This identifies examples on both sides of the bound. The [compact wave construction](PULSES.md) gives exact equal observations under specific geometries. It uses an earlier layout and its sign-count formula is for squared error. The inequality above explains the significance for norm loss. Neither establishes how often such ambiguity occurs in Maze or any other natural dataset. A score near one on Maze is compatible with several causes, including a poor representation, an unmodeled speed distribution, and a true ambiguity.

## What can be diagnosed without changing the learner

Use $p$ for an exterior affine estimate and $f$ for a learned fallback at the **same** checkpoint. The selected prediction $v$ belongs, up to rounding, to the triangle $T(X)=\mathrm{conv}(0,p,f)$. For the realized $y$, define $o(y,X)=\min_{u\in T(X)}L(y-u)$. Then

$$
L(y-v)=o(y,X)+[L(y-v)-o(y,X)].
$$

Both terms are nonnegative, with the first an optimistic lower bound for every selector restricted to these candidates. This is a pointwise statement even for a multimodal conditional law. A large first term limits what a perfect choice between these candidates could achieve. The second term includes unavailable hindsight as well as any learnable error in weighting. Using the true $y$ at inference would be invalid. Do not relabel the difference as recoverable signal.

The plane route is a spatial prior. For the last exterior change $D(u)=b+u^Tg$ at the sampled coordinates, zero-mean symmetric coordinates $U$ and full column rank give $U^\dagger D=g$. The centered patch is recovered exactly **if** the same affine law extends through the hidden region. An exterior affine fit alone says nothing about an interior wave, source or interface which is zero on the sensors. The [tests](test_gradient.py) check the reproduction of the spatial plane on all 18 layouts and the sign and common-offset symmetries. Constant increments have a zero centered plane. The empirical blend includes floating-point floors and is not an exact extension theorem.

## What an acquisition gain would have to mean

Let $Z$ be the pilot. For an action $a$, let $e_a$ be the raw centered error of one frozen reader after that purchase. The target distribution matters. Even with a known reader the optimal deployable risk is $E[\min_a E(e_a\mid Z)]$. It lies between $E[\min_a e_a]$ and $\min_a E[e_a]$. A strict gap between the outer two quantities is possible even when the middle equals the right one. For instance, let an independent fair sign decide which of two purchases has loss zero and which has loss one. Hindsight achieves zero. Every pilot-only rule pays one half.

For a learned rule $a(Z)$ with marginal frequencies $q$, its improvement over a fixed reference $b$ splits exactly into

$$
E[e_b]-E[e_{a(Z)}] =
\big(E[e_b]-\sum_j q_j E[e_j]\big)
+\big(\sum_j q_j E[e_j]-E[e_{a(Z)}]\big).
$$

The first term captures a change in the mix of actions. The second is the value of matching choices to cases. Estimate both within each test panel, distance and training seed, recomputing frequencies in every paired bootstrap. The matched-frequency comparator is a diagnostic randomization reference. Its frequencies are taken from the learned choices, without labels. A learning claim requires a positive second term under both clocks, alongside the other registered checks.

## Why model transfer can fail even with calibrated training losses

Suppose two systems induce the same pilot law and swap the conditional ranking of two actions. A policy sees no system identifier and cannot be strictly better than its best constant action on both when the signs of the advantage are exact opposites. Likewise, identical paid inputs can induce opposite conditional responses on different systems. Consistency of a conditional estimator on synthetic training data does not eliminate these examples.

For Slack the slacks are nonnegative by the reverse triangle inequality. Minimizing the expected score $v-t\log v$ for nonnegative $t$ gives $v=E[t\mid Z]$ when the mean is positive, with limiting optimum zero for a zero mean. If both slacks for each pair are correct, their difference is the conditional expected pairwise gain. Complete-graph averaging then recovers negative expected error up to a common offset. Finite networks fit two means separately, so the predicted slacks need not sum to the actual movement on a new case. This is an estimation principle and an ablation target, with no claim of universal optimality.

The strongest interpretation compatible with this design is transfer conditional on the listed datasets, budget and observation interface. The tests use entirely exterior scalar observations. They do not establish performance with a sparse internal sensor, multiple measured physical quantities, a new experimental instrument or zero observed rows from every target equation family.
