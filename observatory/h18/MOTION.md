# Recoverable evolution from anonymous exterior signals

The key estimation problem is to decide which interior modes of an
evolving field can be predicted from an acquired scalar trace. A mode
carrying high kinetic energy need not have a detectable projection on
the available measurements. Exact observability, statistical
predictability and a positive gain in a chosen loss are distinct.
See [counterexamples](WITNESS.md) and [risk criteria](THEORY.md).

## A population criterion for the spatial representation

Use fixed units per observation, center the trace, and divide by its
standard deviation with a floor. Use source trajectories only. Write X
for the normalized trace, Hⱼ for the equally normalized interior changes
in the five supervised windows, G for E[XXᵀ] and Cⱼ for E[XHⱼᵀ]. The implementation sums the
within-source empirical moments. Accordingly the quoted ridge parameter
on that sum is divided by the number of sources on the average.
To reduce sensitivity to near-silent exteriors, the H in this projection
has an additional common multiplier 1/(0.13 + RMS of all five changes).
This multiplier uses training labels. It determines the basis, never a
test normalization.

For a spatial matrix U with r orthonormal columns, the decrease in ridge
squared risk by predicting UᵀHⱼ from X is

    tr Uᵀ Cⱼᵀ (G+λI)⁻¹ Cⱼ U .

Substitute the minimizing ridge map (G+λI)⁻¹ Cⱼ U and cancel the
constant term. Summing over j gives tr UᵀBU where B is the sum of those
positive semidefinite matrices. In an eigenbasis for B, the coefficients
multiplying the ordered eigenvalues are the diagonal entries of the
rank-r projector onto U. They are in [0,1] and sum to r. Hence the first
r eigenvectors maximize the **regularized linear decrease**. Compare with
ranking by tr Uᵀ E[HⱼHⱼᵀ] U in the same units. Those two optima need not
agree. They give different spatial dictionaries to the very same nonlinear
operator. The theorem does not imply that either dictionary minimizes
the final neural risk or transfers to a new population.


## Two operators and their falsifiers

[Pencil](pencil.py) projects consecutive interior changes onto the learned
spatial basis and regresses the next state. Clamping singular values to
one gives the closest contraction in Frobenius norm. A learned Cayley
rotation and a convex blend of this empirical advance with the identity
are followed by a conditional rotation of displacement and quadrature.
The phases, damping, initial complex amplitudes and steady component come
from the exterior trace. In row-vector notation the mixing is

    Q = (I−K)⁻¹(I+K) [0.65 I + 0.35 A] ,    Kᵀ = −K,   ‖A‖₂ ≤ 1.

Both quadratures use Q. After mixing the two components rotate together
at the rate assigned to the new mode with nonnegative damping. For a
fixed trace the update on these coordinates has norm at most one. The
steady offset is added after propagation. Each frame is decoded using
the same U. This constraint permits transient sign reversal at a given
location. It does not enforce conservation in physical space. Compare
with energy-selected U, constant rates, separate modes and no prior.

[Advance](advance.py) uses two complex components per carrier. Temporal
rotation and spatial propagation have different eigenvectors. Along time
a shared pair evolves by R diag(exp(i t ω)) Rᵀ. Along inward distance
the spatial detector has a second mixing angle and applies different
complex phase and attenuation to each incident mode. Evaluate the
signed real field from the transported pair in every orientation. An
implicit version learns the observation of each quadrature independently
at each location. A direct version lifts the time restriction too.
Holding the trace fixed gives a unitary group in time for each latent
pair. Changing the trace changes the estimate. Spatial and temporal
operators generally do not commute. No global semigroup is claimed.


## What can be learned from adjacent forecast origins?

We supervise five hidden increments with midpoints −3.5, −1.5, −0.5,
0.5 and 1.5 measured relative to a cutoff. A second trace advances the
cutoff by one frame. Three increments are identical across the two
origins. The other increments test a change in the target interval.
[Pair losses](losses.py) compare the predictions in common units and the
change in the two predicted sequences against the true changes. The same
units apply to both members of each pair. No neighboring trace ever
enters a forward call for an individual query.

If two information sets are nested, conditional expectation on the
larger set need not agree with the earlier forecast. Their *difference*
can carry useful information. The actual layouts also discard old
readings on advancing the origin. Penalizing disagreement is a modeling
choice, not an identification theorem. Report variants that omit the
paired loss and variants that permute the neighbors. Include a free
decoder and the standard readers with the identical paired supervision.
The source-only paired checks are linked in [DEVELOPMENT](DEVELOPMENT.md).

## Learnable decisions

[risk](risk.py) approximates the conditional reduction in RMSE along
rays in prediction space. The norm is convex. Therefore the gain relative
to zero is concave in amplitude and its consecutive secants are
nonincreasing. By the reverse triangle inequality these secants, divided
by prediction RMS, lie in [−1,1]. For each predictor a disjoint calibration
fold supplies paired targets at nine amplitudes and four spatial bands.
Each band moves on its own ray with the rest fixed. At inference the
bounded monotone output is accumulated with zero anchor. A separate
joint selector evaluates the sixteen subsets and five scalar choices.
A marginal optimum in each band need not maximize joint utility. Evaluate
both decisions on the entire population, including every refusal, and
report the raw reader without postprocessing.


## Transmitted phase under competing paths

[Exchange](exchange.py) assigns a nonnegative distribution to each mode
pair over three paths, using the same exterior measurements that launch
the mode. The complete distance on each path is traversed before the
three complex amplitudes are combined. In the normal eigenbasis a path
with multiplier b has multiplier exp(−βd + i b k d) at distance d,
where b is 1, 0.48 or 0. All paths have the same positive β per mode.
Their corresponding time scales are 1, 0.43 and 0.16. The reference
frequency uses the magnitude of the normal and transverse wavenumber
pair, a signed reference speed and a bounded adjustment. A stationary
term in distance can still evolve in time. The direction and frequency
need not be the ones in the true PDE. The transverse reference is an
initialization-based prior. Both transverse profiles are trainable.
One intervention unties this reference frequency from the spatial
wavenumber. A second holds the incident rotation fixed at zero and
prevents mixing. Other controls force uniform path probabilities, a
single path or no depth variation.

[Revision](revision.py) adds a reference forecast using only common
measurements for the three overlapping increments. Advancing the cutoff
by one frame leaves 16 readings in common on FourHybrid and 55 on
Thermal1Now. Both views are centered independently and scaled to the
larger of their two normalizers for computing the loss. Centering over
the overlap again removes the separate offsets before the reference
prediction. For error e relative to the reference and a correction c,
the reduction of RMS equals

    [2〈e,c〉 − ‖c‖²] / [‖e‖ + ‖e−c‖].

Use RMS units and the corresponding inner product, with a numerical
floor at the origin. Ground penalizes the negative part of this gain
and excess loss relative to the paired view. Regret penalizes the
amount by which the disagreement exceeds the absolute gap between
the two errors, detaching the latter. Neither loss needs a neighbor
in deployment. The two inputs with a common response are alternative
views. They cannot establish causality of the unobserved dynamics.


## Test the propagation state at the observed rim

[Rim](boundary.py) extends both transverse profiles to a 12 by 12 square
using two trainable end values. At the latest observed increment take the
same complex amplitudes, real and imaginary parts stacked in a, that
forecast the next two steps. For each orientation g the signed map to the
observed rim is B_g. Include only stations for which both measurements
are present. FourHybrid has 16, Thermal1Now has 12. Let e be the observed
increment in the model's units minus the mean of B_g a_g and let
G = mean_g B_g B_gᵀ. Change each a_g by

    Δa_g = ρ B_gᵀ P_m e ,
    P_0 = I / trace(G + λ I) ,
    P_{j+1} = P_j [ 2 I − (G + λ I) P_j ] .

Learn λ > 0 globally and ρ in [0,1] from the common exterior trace. The
initial matrix commutes with G. In an eigenvector of eigenvalue σ ≥ 0
of G, the eigenvalue of G P_m is

    [σ / (σ + λ)] [ 1 − (1 − (σ+λ)/trace(G+λI))^(2^m) ] .

This is in [0,1]. The residual e changes into (I−ρ G P_m)e. Thus the
projection cannot increase the rim error in exact arithmetic. Reversing
the sign cannot reduce it. The code uses m=5, retaining a differentiable
GPU graph. At ρ=1 the update is still regularized and approximate. The
same increment updates the state that generates every interior value.
With ρ=0 the readout reduces to the uncorrected kinetic decoder.

To see why an exterior test alone is insufficient, let D take the
initial state to the final field and let r be the unknown initial interior
error. Improvement in squared error requires
2〈r,D Δa〉 > ‖D Δa‖². The projection gives no information on this sign
without a joint assumption on interior dynamics and measurement error.
Hold out observations **inside** the square at all times, compare the
change in exterior agreement to the change in interior error, and test
the pre-registered policies on the complete population. This correction
is a conditional estimate even though all its inputs were available
to the initial encoder. It is not an independent observation.
