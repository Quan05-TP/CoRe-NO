# Which exterior sensors make internal prediction identifiable?

[General condition](LAGS68.md) · [address computation](placement68.py) · [registered archive comparisons](CONTRACT68.md)

This is a separate, address-only test. No trajectory enters it. It cannot change the historical measurements or the nominated action in the main test.

## Setting

Use a real, scalar, stationary field on the lattice. Work from its population exterior covariance, assume a strictly positive spectral density bounded away from zero, and remove a common offset from each input. The scalar target at each of 16 sites is the difference of the last two levels. Centering these differences leaves 15 spatial degrees of freedom. Suppose the packet autocovariance is observed. Choose additional *historical* measurements before any query. Ask for a single linear predictor determined by this covariance information across every compatible extension. This is an identifiability question for the predictor. It is entirely possible to have a unique best linear rule and a very large random prediction error.

The baseline is the union of the six earlier layouts at all 32 translated locations and times. No translated responses are included at baseline except where already covered by existing measurements. A new sensor position purchases the last two levels at that relative position at **all** historical translations. There are 16 such choices and 65,536 subsets. Cost is the number of distinct additional scalar addresses. A second deployment policy might enforce different costs or allow singletons rather than the bundles studied here.

## A combinatorial simplification

Let $L$ contain all observed lags including their negatives. For a particular allowed packet $P$ and a hole site $i$, define the needed lags
$$
H_i(P)=\{(i,t)-p:\quad t\in\{-1,0\},\ p\in P\}.
$$
Write $J(P)=\{i:H_i(P)\subset L\}$. Then the identifiable subspace of centered response functionals is exactly
$$
\{u:\mathbf{1}^{\top}u=0,\quad \mathrm{supp}(u)\subset J(P)\}.
$$
Its dimension is $(|J(P)|-1)_+$. For a single common subspace for several packets, replace $J$ by the intersection of their site sets. The minimum of dimensions over layouts by itself need not count common directions.

**Proof.** For a missing unsigned lag $h$, fix a packet column. That column can meet the target space-time set at most once at lag $\pm h$. Otherwise the packet site would be a midpoint of two target sites, contradicting exterior placement. The uncentered input row of the cross-covariance coefficient of $u$ at $h$ therefore has entries zero or $\pm u_i$. There is at least one zero column. At most twice the 32 target space-time pairs can match, and this is less than 75. Right multiplying by the offset-removal projection can annihilate the row only when it was constant, hence zero. This forces $u_i=0$ on every site touched by any missing lag. If $u$ is supported on the remainder, every such coefficient already vanishes. Apply the lag theorem. The result can fail for other packet sizes, interleaved sensors, or a different measurement operator. The proof concerns prediction from a *fresh* packet with the earlier population moments specified. It does not exploit correlations of the particular current observation with the particular past realization.

This structure cautions against assuming diminishing returns. When different missing lags are essential for the same contrast, a single acquired lag can have zero value at the empty set and positive value once the other lags have been supplied. More generally the set of observable lags includes cross-pairs of newly added sensors. We enumerate subsets without a submodularity assumption.

## Exact minimum scalar cost in this catalog

For every lag compute a bit vector over all subsets indicating whether some two paid sites realize that lag. A fixed and an added sensor generate an OR clause across bundles. A pair of added sensors generates a two-bit AND clause. OR all ways of generating the same lag. Apply AND across required lags per output site, count the surviving sites and subtract one subject to the floor at zero. Compute true price by giving an address one charge if **any** selecting bundle contains it. Among all subsets meeting each dimension request, minimize cost, then number of bundles, then integer mask. Report the complete frontier for each packet, for the worst dimension and for the common subspace. Compare with a uniform subset conditioned on exactly the same cost, and also on the same number of sites. All subsets from the stipulated catalog are counted. A subset at equal price need not meet the requested dimension.

Two disjoint five-frame windows suffice to compute whether each of the required delays occurs. Required absolute delays never exceed four and the same layouts repeat. Independently audit selected subsets, including the least-cost full design, by matching lag pairs over all four windows and computing missing coefficient ranks from matrices. Bit 0 in the hexadecimal mask means relative site 0 in [the address book](grid68.py). Coordinate order is the project CORE order.

## A directly falsifiable ambiguity example

Choose a missing unsigned lag $h$ at a fixed price. On the integer lattice compare real zero-mean Gaussian worlds with spectra $1\pm2\rho\cos(h^\top\omega)$ under normalized Haar measure, $\rho=0.45$. Each spectrum is bounded below by 0.1. Both worlds have identical exterior covariances and exactly the same Gaussian law at all measured exterior sites of the baseline. Each also has the same law on a fresh purchased packet. Let $B_h$ be the centered, signed cross-covariance coefficient of the missing lag. Conditional means given a centered fresh packet $X$ are $\pm\rho B_hX$ because the covariance of the centered input is the projection itself. Their expected squared separation in RMS units is $4\rho^2\|B_h\|_F^2/16$. Every reader ignorant of the sign has average squared **excess** over the sign-informed oracle at least $\rho^2\|B_h\|_F^2/16$, attained by zero. This follows by pointwise completion of a square and holds even for nonlinear rules. Dividing by average truth energy $30/16$ gives the normalized squared ambiguity number in the table. Pick the single lag maximizing this witness, treating an empty missing list separately. A zero witness excludes this explanation for failure under the model. It cannot certify a good reconstruction.

The original H68 score uses the unsquared RMS loss. No numerical squared-loss witness here is a lower bound of the same size for that score. All physical conclusions still require the actual registered trial. The relationship between covariance sampling and sparse designs has a substantial history, including [Romero, López-Valcarce and Leus](https://arxiv.org/abs/1311.0737). The distinguishing issue here is the much smaller space of **responses** that must be predictable, and the fixed cost of measurements outside an unobserved hole.

## Exact excess for the unsquared norm

[Second calculation](norm_gap68.py). For every layout retain the lag maximizing the preceding *squared* witness and use it for both losses. Also check the packet alone before the earlier union is included. At both gaps every target-input spatial displacement is longer in maximum norm than the side length minus one of the output square. Thus the selected lag never occurs between two response sites. Write $P=I-\mathbf1\mathbf1^\top/16$. The unconditional covariance of the centered change is $2P$ in both worlds. The conditional covariance is identical in them as well,
$$
V=2P-\rho^2 B_hB_h^\top .
$$
With equal prior signs the two conditional means are opposites with equal weights, so the whole conditional distribution is centrally symmetric around zero. Zero minimizes the unsquared loss by symmetry and convexity. Because the resulting loss is the same in each world, the Bayes lower bound is attained for the minimax problem. Given the sign, the centered conditional normal makes its own mean optimal. Revealing the sign is thus worth exactly
$$
1-\frac{E\|N(0,V)\|_2}{E\|N(0,2P)\|_2}
$$
of the aggregate truth scale under the physical experiment's unsquared scoring convention. The same value is an unavoidable minimax *excess* against an oracle that knows the sign. It applies in a fully specified population example only. It is not the full minimax risk over all admissible covariance functions.

We check this ratio two ways. On the 15-dimensional subspace let $\lambda_i$ be the positive eigenvalues of $V$. For $Q=\sum_i\lambda_i Z_i^2$ with independent standard normal $Z_i$, integration by parts gives
$$
E\sqrt{Q}=\frac{1}{2\sqrt\pi}\int_0^\infty
 \frac{1-\prod_i(1+2t\lambda_i)^{-1/2}}{t^{3/2}}\,dt.
$$
Substitute $t=(u/(1-u))^2$ for one-dimensional quadrature. Independently split the standard normal into radius and uniform direction. The radius cancels in the ratio. The squared directional coordinates $D$ have Dirichlet parameters all $1/2$. Put $s_i=1-\lambda_i/2$ and $U=s^\top D$. The ratio reduction is $1-E\sqrt{1-U}$. The coefficients $c_k$ in $1-\sqrt{1-z}$ for $k\ge 1$ are positive and sum to one. The generating function $\prod_i(1-s_i t)^{-1/2}$ has coefficient $(15/2)_k E[U^k]/k!$ with rising factorial notation. After $K$ terms the residual lies between zero and $(1-\sum_{k\le K}c_k)\max_i s_i^{K+1}$. This bounds truncation at the mathematical eigenvalues. The implementation allows for numerical roundoff in eigensolutions and quadrature.

When the table gives a minimum charge it is **additional to the full input bank** and identifies this one lag in the population. It does not buy perfect knowledge of that covariance from a finite history. The control does not refit or rerank any public-system estimator.
