# What the response operators can identify

The scientific question is whether an external observation predicts **how a field changes at an unmeasured location**. A model can predict the typical field accurately and still miss the entire change. The comparisons below separate those two effects. They describe the code and testable hypotheses. No performance result is assumed.

## Shared structure and the comparison unit

A training object supplies external tokens $X$, sparse locations $S$ and labels $y(S)$. A new object supplies $X$ and the query cloud $Q$. Its internal sensor set is empty. A useful schematic for all four paths is

$$
\widehat y(Q) = \mathcal E_{X,Q}\big(T_\theta(X)\big).
$$

$T_\theta$ computes a response in a restricted representation. $\mathcal E$ maps that representation to the requested locations. A restriction determines how values between observations can vary. Training error on $S$ alone cannot validate that choice. The maps can be nonlinear and each system is fitted separately.

| Arm | Representation | Spatial assumption |
|---|---|---|
| `Propagate` on a shared trace layout | Fitted responses at the common support | Reflection, radial structure and possible gaps inferred from geometry |
| `Propagate` with selected excitations | External moments, local integrals and face projections | Attenuation and delay tied to distance from a face |
| `Continuity` on HX and LDC | Trace histories and support amplitudes | Parity, with an optional coupled velocity extension |
| `WeakModes` on EL and PO | Boundary lifts and a shared mean field | Approximate constant-coefficient elliptic energies |
| `Flow` on CY and AR | A velocity reference and dimensioned correction | An inflow-aligned, displaced wake |

Only the first two rows and the fallback below belong to the `Propagate` dispatcher in [runner.py](runner.py). The three specialists are **separate arms**, assigned by the experiment plan in [public_replay.py](public_replay.py). They encode knowledge of channel semantics and geometry. An identical observation packet allows different physical priors. A table taking each system's best arm after scoring measures retrospective selection. A deployable selector would need a fixed rule evaluated on new data.

The candidate contribution is the specific coupling of external variation to spatial extension and the experiments that distinguish its value from mean prediction and regression capacity. Harmonic extension, kernel interpolation, static condensation, wake coordinates and ridge regression have established mathematical foundations. The arguments here establish properties of the implementation within explicit assumptions. They establish no priority claim.

## Two diagnostics that apply across systems

### What is determined by the support?

Consider one channel and a **fixed** trial space $y=g(X)^T C\phi(q)$. Stack rows $g^T\otimes\phi^T$ with square-root weights into $A$ on observed pairs and $B$ on hidden pairs. Use row-major vectorization $c$ of $C$. For consistent noiseless observations $b$, the hidden field is unique over all compatible coefficients exactly when

$$
\ker A \subseteq \ker B.
$$

**Proof.** Two fits differ by a vector $v$ with $Av=0$. Their predictions differ by $Bv$. If any such difference is nonzero, adding and subtracting $v$ from a fit constructs two indistinguishable fields. Even full marginal ranks can fail. In two dimensions observe the basis pairs $(1,1),(1,2),(2,1)$. The coefficient $C_{22}$ is completely free.

For a coefficient ball of radius $R$, let $c_0=A^+b$ and $P=A^+A$. With exact rank, $\|c_0\|\le R$ and unit total query weight, the minimax hidden weighted RMSE is

$$
\sqrt{R^2-\|c_0\|^2}\,\|B(I-P)\|_2.
$$

Indeed, $c_0$ is orthogonal to the nullspace, so the remaining norm budget is a ball there. Predicting $Bc_0$ attains the upper bound. Opposite perturbations along a maximizing direction force at least this much error for any prediction by the triangle inequality.

[identifiability.py](identifiability.py) distinguishes unresolved modes from noise amplification. For truncated inverse $A_r^+$, $P_r=A_r^+A$, a single row $h$, and $\|b-Ac\|\le\eta$, the error of $hA_r^+b$ is bounded by $R\|h(I-P_r)\|+\eta\|hA_r^+\|$ by expansion and Cauchy–Schwarz. Report the cutoff, normalization, residual and actual witness tolerance. A small singular value need not be zero. This diagnostic requires an explicit choice of dictionary and norm. It supplies no automatic certificate for a trained nonlinear network. The separate ellipsoid argument in [README.md](README.md) concerns `Response`.

### Could ridge regression explain a gain?

Fix a design $Z$, its column scaling and a positive penalty $\lambda I$. Absorb quadrature weights into its rows and the labels $b$. For a query row $z$ the primal ridge prediction equals the linear-kernel prediction

$$
z(Z^T Z+\lambda I)^{-1} Z^T b
=z Z^T(ZZ^T+\lambda I)^{-1}b.
$$

**Proof.** Expand $(Z^T Z+\lambda I)Z^T=Z^T(ZZ^T+\lambda I)$ and multiply on each side by the corresponding inverse. A free intercept can be handled by weighted centering and restoring the mean. For a correction model subtract the fixed reference first and include output gates in the design.

Thus a linear fit on propagated features defines a kernel on the **joint pair** $(X,q)$. It can encode motion of a spatial pattern with its driver. A win over a particular separable kernel mixture would support the representation or fitting choices. To isolate an advantage of neural fitting, give ridge the same features, prior, output transformations and opportunity to tune within the budget. If a representation uses labels to select features, repeat selection inside training folds for a full cross-validation estimate. Analytic leave-one-out residuals with a fixed design assess only that conditional fit.

### Does the correction predict the missing response?

Let $m$ be a reference, $r=y-m$, and $d$ a proposed change in the same output units. For the same per-object weighted squared loss,

$$
\|r\|_W^2-\|r-d\|_W^2 = 2\langle r,d\rangle_W-\|d\|_W^2.
$$

This follows by expanding the square. A correction helps exactly when its alignment with the missing field exceeds half its energy. A large correction with weak alignment is a specific explanation for deterioration. If $d$ is the difference between two separately fitted arms, the identity measures their total difference. Only a shared frozen reference isolates a residual head.

On common held-out coordinates, also compare $\widehat y_i-\widehat y_j$ to $y_i-y_j$ for prespecified pairs of independent objects. A shared additive trend cancels exactly. Pair objects with comparable geometry and changing drive. For different query sets, use a common evaluation grid if available or omit this diagnostic. Differences between observational objects alone cannot establish a causal intervention. These are proposed diagnostics beyond the standard per-object score.

## Propagate

[mesh.py](mesh.py) checks for shared monotone traces and a common, distinct support cloud. An eligible training layout activates `Mesh` unless `NoMesh` is requested. The default fits trace features and their products to support fields with shrinkage toward a separable template. It then applies a geometry-dependent continuation. `MeshDual` uses ridge with leave-one-object-out regularization selection. `MeshLinear` also drops quadratic terms. Both retain the spatial rules. Full unlabeled query clouds are needed for gap detection. Changing the query set can change a prediction at a retained site.

On other layouts [lift.py](lift.py) screens signed channels by balance, variation in magnitude and predictive association with training field moments. It uses training labels. The screen requires at least 12 objects. If no slot passes, [propagate.py](propagate.py) falls back to the ordinary context model. Check `mesh` and `signed` in the development receipts before interpreting any ablation.

For selected slots the model approximately projects face samples onto nine sine modes with exponentially localized weights. Write $t$ for the tangential coordinate, $d$ for inward distance on the unit square and $k$ for a positive integer. One trial factor is

$$
H_k(t,d)=\sin(k\pi t)\frac{\sinh(k\pi(1-d))}{\sinh(k\pi)}.
$$

Its tangential and normal second derivatives are $-(k\pi)^2H_k$ and $+(k\pi)^2H_k$. Thus it is harmonic, equals the sine trace on the originating face and vanishes on the other three. Its high frequencies decay rapidly with depth. Other features change the decay rate or use a delay $(1-d/c)_+$ and integrated response. These are hypotheses about propagation. Approximate quadrature, spatial multipliers and learned combinations do not preserve the boundary value problem in general.

The deterministic trend fits at most 64 retained response columns times six spatial factors by weighted ridge. A learned branch multiplies linear drive features by context-dependent coefficients. **Conditional superposition** holds in physical units for active `Propagate`, `ModeOnly` and `NoTrend`. Fix the fitted state, geometry, masks and all unselected inputs. Selected amplitudes have zero centering and enter only linear maps with no additive bias. The conditioning coefficients are fixed. Conversion back to physical units cancels the subtracted standardization offset. Consequently $F(au+bv)=aF(u)+bF(v)$. This imposes zero physical response at zero selected drive. A nonzero background field or nonlinear forcing can invalidate the assumption. `JointModes` lets the drive change conditioning and can violate additivity.

## Continuity on HX and LDC

[continuity.py](continuity.py) uses a travel clock only when it finds a single dynamic trace with the required three selected columns. Otherwise it reuses the mesh trace basis. For normalized samples $u_0,\ldots,u_N$, let $v_i=(u_i+u_{i+1})/2$ and $D_i=\exp(-\sum_{j=i}^{N-1}|v_j|/(N\tau))$, with $D_N=1$. Its travel statistic is

$$
D_0u_0+\sum_{i=0}^{N-1}(D_{i+1}-D_i)v_i.
$$

The weights are nonnegative and telescope to one. This proves constant preservation and a range bound for each statistic. The quadratic regression that follows has neither guarantee. A signed square-root fit with inverse $z|z|$ is used on selected nonlinear radial channels.

The extra velocity rule requires a detected gap, four unambiguous channel roles and enough front and rear support. A three-channel LDC layout cannot supply four distinct roles. Check the actual role assignments and fallback before attributing an effect to this rule. The base spatial rule remains available. For the active rule let $(a,b)=(x-y)/\ell$ and $k=\exp(-(a^2+b^2)/2)$. The kernel is

$$
K(x,y)=k\begin{pmatrix}1-b^2&ab\\ab&1-a^2\end{pmatrix}.
$$

It equals the mixed rotated gradients of $\ell^2 k$ in $x$ and $y$. Each column has zero divergence in $x$ because the mixed partials commute. Reflected columns and fixed linear combinations retain this property. The final field uses only the first projected component upstream, adds an optional linear term estimated from an axial contrast, and applies a spatial taper. The other component follows a separate extension. **Global incompressibility is unproved.** The extra term models a possible missing out-of-plane derivative. It cannot measure it.

## WeakModes on EL and PO

[variational.py](variational.py) constructs a triangular mesh from the first boundary cloud. It assumes a common convex exterior, adequately sampled separated holes that can be ordered around their centers, and interpretable mixed boundary tokens. Nearest-sample alignment, centroid filtering and interpolation on a rebuilt triangulation can introduce error near holes.

The scalar stiffness uses gradient energy. Vector candidates use two uncoupled scalar solves or the density $2\|\operatorname{sym}\nabla u\|_F^2+\rho(\nabla\cdot u)^2$ with $\rho$ in $\{0.5,2,8\}$. Let $I$ denote interior degrees of freedom and $B$ boundary degrees. Stationarity of the unforced quadratic energy in $u_I$ gives

$$
u_I=E u_B,\qquad E=-K_{II}^{-1}K_{IB},\qquad S=K_{BB}+K_{BI}E.
$$

Substitution leaves boundary energy $u_B^T S u_B/2$. With fixed values on $F$, free indices $U$, lumped Robin diagonal $D$ and load $f$, differentiation gives $(S_{UU}+D)u_U=f_U-S_{UF}u_F$. The minimizer is unique for a positive definite reduced system. A pseudoinverse chooses a numerical gauge in singular cases. Incompatible loads may leave a residual.

The method calibrates separate prescribed and natural lifts plus a shared spatial trend against sparse training labels. Mixing and interpolation can violate the original boundary conditions. A shared trend cannot recover arbitrary object-specific hidden sources. For example, add a smooth bump supported strictly inside an unmeasured open set to a Poisson solution and subtract its Laplacian from the unknown source. Every observed value and boundary trace stays fixed while the interior changes. This counterexample requires freedom to change the source.

## Flow on CY and AR

[flow.py](flow.py) uses a cylinder fit with a quadratic inlet profile on CY and a panel solve on an ordered two-sided airfoil contour on AR. It uses no pressure taps. Let $s,t$ be along-flow and transverse coordinates in body lengths, $g$ a circulation proxy, $h$ a width and $s_+=\max(s,0)$. The proxy slope $g/[2\pi(s+0.75)]$ integrated downstream from zero gives

$$
\delta(s)=\frac{g}{2\pi}\log(1+s_+/0.75),\qquad
\xi=\frac{t-\delta(s)}{h\sqrt{1+s_+}}.
$$

The Gaussian deficit $G=\operatorname{sigmoid}(s/h)e^{-\xi^2/2}$ has derivative $-\xi G$ and negative second derivative $(1-\xi^2)G$ in $\xi$. These give signed shear and curvature features. The widening law and circulation proxy are modeling choices. The features are not observations of vorticity. Adding a scaled correction to the velocity and pressure references gives no general guarantee of wall conditions, conservation or positive turbulent viscosity.

## Falsifiable comparisons

The following directions are hypotheses. A tie or reversal weakens the specified explanation. Inspect inactive branches and identical predictions before counting evidence.

| Hypothesis | Comparison and interpretation |
|---|---|
| The spatial prior improves extrapolation beyond adaptive smoothing. | Compare each declared arm with `Kernel` and the strongest applicable domain controls. `Kernel` calibrates 12 driver choices crossed with five spatial choices using object and spatial holdouts. Report every system separately. |
| Learned corrections add value after signed propagation. | On active EL and PO runs, `Propagate` should beat `ModeOnly`. Compare `NoTrend` for the deterministic term and `JointModes` for conditioning. `Conditional` also changes the offset and features. |
| Common geometry matters for missing centers. | `Propagate` should beat `NoMesh` on HX and LDC. Compare `MeshDual` with `MeshLinear` for quadratic response under the same spatial prior. Mode ablations routed to the identical mesh are uninformative. |
| Trace fitting and the axial contrast each help. | Compare `Continuity` with `ContinuityPRESS` under shared spatial rules. On HX compare `NoFlux` for the contrast alone when active. A comparison with `Mesh` changes several mechanisms at once. |
| The richer shared trend explains a gain. | `WeakModes` uses 169 cosine products versus seven polynomial features in `Variational`. Both share weak lifts. Check whether the advantage disappears on paired field differences. A trend-only arm and separate coupled versus uncoupled fits would be needed to attribute gains to elasticity. |
| A displaced wake improves the correction. | Compare `Flow` with `FlowStraight`, especially downstream at large absolute circulation. On AR the fourth-channel correction envelope also changes. Compare `FlowRidge` for the same 58 features and output scales, then `FlowPotential` for the reference alone. |

### Reporting boundary

- HX and LDC have permanent central gaps. The four other public systems require separate descriptions of spatial coverage. Public replay uses one object per group, full available HX, LDC and CY query sets, and 256 systematic area draws for EL, PO and AR. Area sampling does not make a square-root loss unbiased.
- Public replay commits predictions before scoring previously used public objects. Treat it as retrospective re-evaluation. The [audit](audit.py) compares paired per-object errors. Report ratios of means, intervals, all losses and multiplicity adjustments. Three seeds share one panel. Repeated deterministic fits supply no independent data.
- The common 30-second target includes setup and solves. Report actual fit times, steps and separate inference times. Analytic fits can finish early and timed fits can overrun. The 200-step comparisons require complete development snapshots. Public replay uses final weights only. Neither timing nor step count establishes equal FLOPs.
- A supported conclusion names the arm, comparator, training support, query protocol, measured effect and cost. Cross-system transfer requires evaluation on systems excluded from method selection and fitting. These experiments alone cannot establish universal superiority, a newly identified physical law, or recovery of an unrestricted hidden field.
