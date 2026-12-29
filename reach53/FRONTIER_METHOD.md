# A conditional test for extending a spatial pattern

[Protocol](FRONTIER_TEST.md) · [Reader](frontier.py) · [Action graph](frontier_policy.py) · [Training paths](frontier_train.py)

## A finite-dimensional decision

Let $O$ contain one paid packet and let $Y$ be the last central increment. Center the 16-vector with the orthogonal projection $C$. The network first proposes a mean and a signed pattern $p(O)$ with zero spatial mean. Its variation combines temporal secants, spatial differences and products of increments with their averages on nested neighborhoods. The products test whether increments at different stations tend to reinforce or cancel. The ordering uses only measured positions. Eight coordinate frames vote in the original coordinates. Sign reversal negates the proposal and leaves the strength decision unchanged. A constant observation produces zero.

For fixed $O$ and fixed nonzero direction $p$, consider centered RMS risk along the ray

$$
  R(a)=E[ |a p-CY|_r \,|\, O],\qquad |x|_r=\sqrt{x^T x/16},\quad 0\le a\le 1.8 .
$$

The declared aggregate score normalizes sums by the zero-reader sum on each panel. The ray criterion targets the numerator under a conditional source distribution. A change in population or family weights can change the optimal conditional decision. The full, uncentered field is an additional constraint.

Define $D(a)$ as the inner product between $p$ and $ap-CY$ divided by their **Euclidean** norms, using 1 when the residual vanishes. Then the right derivative of $R$ is $|p|_r E[D(a)\mid O]$. Indeed the norm is convex along a line, its right derivative at a zero residual is $|p|_r$, and all difference quotients are bounded by $|p|_r$. This justifies taking the one-sided derivative through the conditional expectation. The derivative is nondecreasing. The smallest minimizing gain is the first nonnegative right derivative clipped at the right endpoint. In particular,

$$
 R'_+(0)/|p|_r =
 \Pr(CY=0\mid O) -
 E[\cos(p,CY)\,\mathbf{1}_{CY\ne0}\mid O].
$$

An atom at zero invites a genuine decision to stop. A vector with the wrong direction cannot be repaired by increasing its magnitude. A zero proposal is invariant to the choice of gain.

For fixed observed direction, cross entropy against the fractional label $(1+D)/2$ has population optimum equal to its conditional expectation in probability space, allowing limits at the endpoints. The curve is constrained to be increasing through nonnegative logit increments. We train the head with stopped gradients on the proposed ray. The inference grid contains zero and 12 midpoints spaced by 0.15. The code interpolates a crossing and saturates at the cap. The derivative at the cap is not measured. The implemented approximation can incur discretization error, especially with atoms. The conditional expectation statement applies to an unrestricted calibrated estimator with sufficient inputs. The learned head compresses its inputs, the representation changes during fitting and the decision is not guaranteed to transfer. The method estimates a restricted recovery decision, not uniqueness of the system or a global optimum over fields.

## Information acquisition

For each pilot $X$ compute training outcomes from one simulated reality with six possible purchases. Let $e_i$ be centered RMS error and $m_{ij}$ be RMS distance between the two predicted centered fields, both divided by the same positive scale measurable from $X$. The reverse triangle inequality ensures $|e_j-e_i|\le m_{ij}$. For $m>0$, predict the soft target $(1+(e_j-e_i)/m)/2$ with weight $m$. In the unrestricted population optimum, its signed probability times a separate regression of $E[m\mid X]$ recovers $E[e_j-e_i\mid X]$. Edges with zero movement contribute zero to this ideal quantity. The implementation floors very small denominators for stability.

With oriented incidence matrix $B$ for the complete graph of six actions, use $B^T \hat d/6$ as action scores. For consistent expected differences this equals the negative expected loss up to a shared constant since $B^TB=6I-\mathbf{1}\mathbf{1}^T$. For inconsistent predictions it gives the zero-mean least-squares projection onto action potentials. The projection removes cycle disagreement. It does not certify greater utility than the best constant. At inference only 27 pilot readings plus geometry and time are used. The other 48 readings arrive after the decision.

The paired labels, directional derivatives and all alternatives are generated on synthetic training sources. The real trajectory answers and other purchases cannot enter deployed inputs. The theorem concerns the ideal field and score models. Improvement of the learned operator, regret on held trajectories and transfer to unknown dynamics are empirical questions.
