# H128–H130 · Which changes to a spatial estimate have recoverable value?

[Moment estimation](qp129.py) · [Held-out development](dev129.py) · [Optimization test](audit129.py) · [Numerical results](probes129/solver.csv) · [Short sign screen](convert128.py) · [Matched adaptation](train130.py)

[Displacement coverage](RECOVERY125.md) and [a sign counterexample](RECOVERY127.md) motivate a smaller target. Given a spatial estimate and two corrections, what part of either change is useful even under bounded error in a few projected moments? No assumption about recovering a unique wave speed or numerical solver is required. An assumption relating those moments to the new population is essential.

## Conditional decision

Use the RMS inner product on the 16 centered entries and the three orthogonal [cosine bands](DEVELOP114.md). Condition on the whole allowed observation $o$. A reference $b$, and two directions $D_1,D_2$ in one band are measurable functions of $o$. Here they are the differences of a fitted state and a learned reader from the common gain-adjusted spatial estimate. The conditional target is $Y$ with finite second moment. Define
$$
 G_{ij}=\langle D_i,D_j\rangle,\qquad
 \mu_i=\mathbb{E}[\langle D_i,Y-b\rangle\mid o].
$$
All responses in this formula have been divided by the same positive exterior scale. The target residual may contain components perpendicular to both directions. For $0\leq v\leq c$ coordinatewise the exact conditional reduction in squared error from adding $Dv$ is $2\mu^\top v-v^\top Gv$. Suppose only that $\mu\geq l$ coordinatewise. For any $\lambda>0$, choose
$$
 v_*=\mathop{\rm argmax}_{0\le v\le c}
     \{2l^\top v-v^\top(G+\lambda I)v\},\qquad
 M=2l^\top v_*-v_*^\top(G+\lambda I)v_* .
$$

**Proposition.** The unique maximizer is the minimax action for the regularized gain over the moment box with lower corner $l$. It is zero exactly when no coordinate with a positive upper limit has a positive lower moment. If the true conditional moments satisfy the lower bounds, the conditional gain without the penalty is at least $M+\lambda\|v_*\|_2^2\ge0$. For arbitrary moments the lower bound becomes
$$
 M+\lambda\|v_*\|_2^2-2 v_*^\top (l-\mu)_+ .
$$
For three orthogonal bands the gains add. If the residual directions in a band are linearly independent, the least favorable corner is attainable by a conditional mean with projection $D G^{-1} l$. With dependent directions arbitrary moment pairs may be infeasible. The rectangle is then an outer set and the guaranteed bound can be loose. If the conditional moments are exactly known the difference between maximizing the unpenalized gain on this box of actions and using $v_*$ is bounded by
$$
 \lambda\|c\|_2^2+2\sum_i c_i|\mu_i-l_i|.
$$

*Proof.* Expand the square. The minimum over the moment rectangle occurs at the lower corner by nonnegativity of action coordinates. The strictly positive definite penalized Gram matrix implies strict concavity. The zero action is admissible, and the directional derivative there is twice the corresponding lower moment. Evaluate the true gain at the optimum and use nonnegativity again. For the last display subtract the penalized objectives of the two actions, drop their nonpositive difference and use $|v_i-v_{*,i}|\le c_i$. Sum across orthogonal projections. In two dimensions the unconstrained solution if feasible and the four one-dimensional edge maxima exhaust the possibilities. Adding the clipped unconstrained point and zero is harmless. The solver uses this finite comparison. A projected first-order residual was below $1.6\cdot10^{-15}$ on 32,768 float64 cases including parallel, opposite and zero directions.

A positive move can have value jointly even when its standalone moment is negative. For example, with $G_{11}=G_{22}=1$, $G_{12}=-.8$, $l=(.4,-.1)$ and $\lambda=.01$, the two coordinates of the unconstrained solution are both positive. This is why setting the off-diagonal to zero is a useful control. Upper limits and diagonal regularization keep numerical cancellation in check.

## What the estimator can test

Use the same signed increment, axes, orientation and loss weights as the previous studies. A candidate state uses exterior likelihood, historical fitting, withheld-window discrepancy and inferred time. A separate reader needs a single past record and one request. The estimator first constructs a purely spatial mixture from risk under four exterior deletions, current smoothness, the fixed H53, kriging and adaptive kernels. Estimated mismatch, bandwise agreements and historical errors enter a small decision network. The two responses are normalized with their regularized energies. It predicts centers and scale adjustments for two lower moments. Its training loss combines a physical RMS objective with clipped regression on directional moments and a dispersion surrogate. Caps and changes of units enter both the objective and the interpretation. Its outputs are **working** lower estimates, with no distribution-free confidence level. Comparing empirical gains to claimed margins after transfer is a falsification test. A violation on one realization does not disprove a conditional expectation inequality.

In the actual implementation $\lambda=.002(\|b\|^2+\|b_0\|^2)+10^{-5}$ in each band where $b_0$ is the pre-gain spatial mixture. The reported model margin is $M$ in normalized squared units. Truncating input features and casting to float32 can introduce numerical departures from the ideal band decomposition. The primary scientific metric is a ratio of sums of RMS magnitudes and can differ in sign from an improvement in expected **squared** error. No theorem about that ratio, empirical calibration, generalization to a new equation or conference acceptance follows.

## Development comparison

Only earlier development episodes, fixed H53 as the optional reader, training replicate zero. Within each run exclude the predicted group from calibration labels. The three challenges Drop, Vortex and Arena never supply gradients. Systems were already used for design and are not fresh validation data. [Protocol and outputs](probes129/macro.csv) include all tested settings, steps, both gaps and query-time changes.

| Calibration, 384 steps | Far public | Far simulation | Near public | Near simulation |
|---|---:|---:|---:|---:|
| H128 soft score, Bound | .80817 | .64290 | .51978 | .20473 |
| H129 quadratic, Envelope | .79947 | .66407 | .51389 | .20407 |

The quadratic rule reduces public error slightly while losing some long-gap advantage on simulations. The H129 NoReader refit has far public error .79807. The reader values still enter its diagnostics. The action is blocked. At this point the difference gives no evidence that this neural readout is needed. H130 removes the unavailable readout from the **features too** and trains again. Its OmitLaw control replaces the fitted state before decision features and zeroes its diagnostics. The remaining proposals still include learned spatial predictions, history and priors. OmitBoth breaks both connections. A point action, doubled penalty, no state bias and diagonal Gram control address different questions.

[Full H128 results](probes129/scores128.csv) · [H129 results](probes129/scores129.csv) · [48 checks on assembled features](probes129/tests.csv). These last checks are for the decision layer initialized at fixed random weights. They do not test the underlying nonlinear solver. The H129 diagnostic key was renamed after a table serialization error and its failed launch is excluded. All numerical work was run on the cluster. Archive SHA-256 `b67afe2aa8e4bd2c954f0de3d58dba980adefdf654056291148c64a37a55056e`.
