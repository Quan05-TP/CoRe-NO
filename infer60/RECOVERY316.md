# Recovering a change at a hidden location

[Calculation](blind315.py) · [Stable version and design](stable316.py) · [Near twins](probes315/twins.csv) · [Rechecked small systems](probes316/bounds.csv) · [Observation decisions](probes316/design.csv)

## A conditional decision problem

For one lifted initial state and candidate evolution write $a$ for an unknown defect in physically specified coordinates. A perturbation changes recorded history by $A a$ and the 16-dimensional centered last difference by $D a$. Both operators use the same propagation. Let $f$ be the actual residual at the instruments, $b$ the nominal prediction, $R$ an a priori radius and $\sigma>0$ a scale. We assume a *single* budget

$$\|a\|^2+\|Aa-f\|^2/\sigma^2\le R^2,\qquad y=b+Da.$$

Set $S=(I+A^\top A/\sigma^2)^{-1}$, $\hat a=S A^\top f/\sigma^2$, $q=\|\hat a\|^2+\|A\hat a-f\|^2/\sigma^2$. Completing the square gives the exact response set

$$b+D\hat a+\sqrt{R^2-q}\,D S^{1/2} \mathbb B_2$$

if $q\le R^2$, and an empty set otherwise. The center minimizes worst absolute error, with radius $\sqrt{(R^2-q)\lambda_\mathrm{max}(D S D^\top)}$. Containment follows by the operator norm. Optimality follows from the two opposite perturbations along a maximizing singular vector. The square root of the trace is a conservative alternative to the spectral radius factor. For nonzero nominal direction $d=D\hat a$, subtracting squared losses gives the optimal scalar move along it,

$$\eta=\max\left(0,1-\frac{\sqrt{(R^2-q)d^\top D S D^\top d}}{\|d\|^2}\right).$$

The lower bound on improvement at that step is $\eta^2\|d\|^2$. With multiple clocks or laws the set is a union. All candidates that are plausible under the stated assumptions must be included for a uniform guarantee. A known-law certificate cannot be used as that guarantee. The [projection argument](BASELINE297.md) applies to a convex hull of the union. These linear inverse-problem results use ordinary least squares and support functions. We make no priority claim for the identities.

## Limits of recovery

For the noiseless linear problem with no source constraint, the response is identifiable exactly when $\ker A\subseteq\ker D$. Necessity follows from the pair $\pm a$ in a nontrivial target direction in the null space. For sufficiency define $T(Aa)=Da$ on the range. The inclusion makes this well defined. A small singular value of the observation map matters only through its image under $D$. Rank deficiency alone does not imply a large response ambiguity.

H315–316 use the native geometries and the observation schedule, with **zero clamped boundary from the first frame** and a specified evolution. They are controlled linear experiments. The actual release does not satisfy every one of these assumptions. We examine the two possible equations on both meshes at $T=13,17$ with matched constants. Normalize $A$ by RMS row norm, $D$ by its spectral norm. At $\sigma=10^{-4},R=1,f=0$, using all readings, the achieved relative ambiguity is about $5.6$–$7.2$ parts per million in the 16-dimensional diagonal source family. The 100-dimensional square source family gives $1.5$–$4.9$ parts per hundred thousand. With an arbitrary unit-mass initial condition, attained values range from about .256 to essentially one. This is relative to the *largest possible target under a source budget*, not the individual trajectory's target norm.

At $T=13$ on the disk, for waves, H315 gives a unit-mass witness with normalized exterior norm below $2\times10^{-16}$ and response above .99999999. The negative of that witness produces the opposite response. An observer facing adversarial error of the stated tolerance can see the same zero signal in both cases. No point estimate can uniformly recover a smaller error. This is a numerical witness in a specified forward model. We do not infer an exact floating-point null or a failure of recovery under the much stronger public sine prior.

Five of 576 H315 comparisons had a gap exceeding .0002 between the computed support and the actual forward objective of a normalized witness. All were in the 512-mode source basis at $10^{-6}$. H316 replaces the small normal-equation results, using a double-precision thin SVD on the supercomputer for all 384 small cases. The maximum absolute gap is $1.55\times10^{-11}$ or less. Use the original [wide results](probes315/bounds.csv) for smooth and mass, with forward-checked lower bounds. This calculation is not interval arithmetic.

## Decisions at a common cost

With the first 3,916 measurements and nine extra readings at $T-2$ fixed, each action adds a pair at one distinct non-clamped site at $T-1,T$. All actions use the same scale determined by history alone. The earlier H315 band comparison changes normalization across subsets. Use H316 for comparing designs. For remaining measurements and target rows stacked in $V$, let $K=V S V^\top$. Conditioning on rows $L$ subtracts

$$K_{:,L}(\sigma^2 I+K_{L,L})^{-1}K_{L,:}.$$

This follows directly from the matrix inversion lemma. The worst contrast radius is the square root of the leading eigenvalue of the target block for the centered, zero-residual experiment. A greedy rule can minimize this value after each pair. Entropy uses the determinant of the new observation covariance, A-design reduces target trace. Include proximity to the patch, distance from the wall, maximin spacing and four fixed random orders. No global discrete optimality follows from greedy choices.

Mean **fractional reduction** of the initial worst radius, eight pairs, over 2 shapes × 2 laws × 2 times × 2 scales per source assumption.

| Sources | Target spectral | Target trace | Entropy | Closest to patch |
|---|---:|---:|---:|---:|
| Diagonal 16 | .001659 | .001601 | .000595 | .000615 |
| Square 100 | .014709 | .014191 | .013100 | .002783 |
| Square 144 | .017753 | .017439 | .016202 | .003503 |
| First 512 modes | .029620 | .029071 | .027132 | .025983 |
| Smooth | .014496 | .013997 | .012734 | .012708 |
| Unit mass | .011984 | .011936 | .011771 | .011768 |

At eight pairs spectral selection beats entropy in 90 of 96 cells by more than $10^{-9}$ in the fractional reduction. These are correlated calculations, with a criterion aligned to the algorithm. The benefit in absolute terms is small, especially when the available sites cannot substantially constrain the center. [All cuts](probes316/design.csv) include 0, 1, 4, 8, 12 and 16 pairs. This diagnostic does not change the fixed-sensor public test, which uses all 3,991 readings.
