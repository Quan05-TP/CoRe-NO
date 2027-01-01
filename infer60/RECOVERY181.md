# H181 · Identifiability of the response under nonlinear evolution

[Problem](PROTOCOL168.md) · [Development context](RECORD178.md) · [Implementation](engine181.py)

## A local certificate with an explicit failure term

Let $s$ include initial amplitudes and law coefficients. At a fixed family and query time let $F(s)$ and $T(s)$ denote the paid data and the centered internal response, with any fixed whitening absorbed into $F$. Use Euclidean norms here, dividing spatial norms by four when reporting RMS. For the following statements the matrices $A$ and $B$ can be the exact derivatives or the finite differences actually used by the solver. The linearized hidden response is determined by the observations for arbitrary parameter perturbations if and only if
$$
\ker A\subseteq\ker B .
$$
Necessity follows by comparing a null perturbation with zero. For sufficiency, $BA^+A=B$ since $A^+ A$ projects onto the orthogonal complement of $\ker A$. Hence the hidden perturbation equals $BA^+$ times the measured one. Small nonzero singular values can still produce poor conditioning. Counting scalars alone does not settle either question. Two identical observation times, or two times under static evolution, can repeat precisely the same 33 rows. A 49-dimensional band-limited basis has no guaranteed full rank from those rows.

Let $K=A^\top A+R$ with $R\succ0$ and $h=K^{-1} A^\top r$, for measured discrepancy $r$. Suppose at the true displacement $v$ the following bounds hold:
$$
\|r-Av\|\leq\epsilon,\qquad
\|R^{1/2}v\|\leq b,\qquad
\|T_{\rm true}-T(s)-Bv\|\leq\tau .
$$
Then the error of the linear response update is bounded by
$$
\|T_{\rm true}-T(s)-Bh\|
\leq\tau+\|BK^{-1/2}\|_2
\sqrt{\epsilon^2+b^2-\|r-Ah\|^2-\|R^{1/2}h\|^2}.
$$
To prove this, complete the square in $J(u)=\|r-Au\|^2+\|R^{1/2}u\|^2$. Then $J(v)=J(h)+\|K^{1/2}(v-h)\|^2$. Apply the triangle inequality and the operator norm. If the radicand is negative the asserted bounds are inconsistent. For the linear joint ellipsoid $J(v)\leq\epsilon^2+b^2$, this radius before the additive term is attained by a top right singular vector, scaled appropriately and mapped through $K^{-1/2}$. Opposite endpoints give a matching minimax lower bound on linear recovery for that ellipsoid. The two *separate* bounds define a smaller set, where equality need not hold. Clipping the update adds at most the norm of the clipping displacement. A different unknown family or clock requires a union over their individual response sets, including their center differences. Choosing just one family does not control that union.

If exact Jacobians exist on the line segment and are Lipschitz with constants $L_F,L_T$, and $\|v\|\leq a$, their Taylor remainders are bounded by $L_F a^2/2,L_T a^2/2$ by integration along the segment. For numerical Jacobians add the operator errors times $a$. Measurement noise, truncation and solver errors need their own allowances. Selection, clipping, changing adaptive step counts and high-frequency fronts can invalidate small-radius assumptions. Without trustworthy bounds, the numerical quantity $\sqrt{\operatorname{tr}(BK^{-1}B^\top)}/4$ used in the code is an RMS sensitivity factor. It upper-bounds the normalized operator factor, **not** the unknown overall error.

For another paid block $W$ at a fixed point, the reduction in squared Frobenius sensitivity is exactly
$$
\operatorname{tr}\left[BK^{-1}W^\top(I+WK^{-1}W^\top)^{-1}WK^{-1}B^\top\right].
$$
This follows by subtracting the two inverse normal matrices. An observation can identify a parameter without reducing hidden error when $BK^{-1}W^\top=0$. The formula is local, ignores added model bias and requires consistent noise scales. The present test keeps the observation block fixed. It establishes no global optimal-design theorem.

## The actual algorithm

For the early field fit we assume a periodic 128-grid, a zero-mean smooth initial field, and a support square of half-width three. There are 48 real amplitudes. Initially 36 measurements are available at time zero and 388 at each of times one through ten. Estimate midpoint spatial derivatives from the first dense pair by regularized Fourier regression. Regress its changes on four competing libraries. All include diffusion. The additions are a cubic reaction, a diagonal scalar flux, or inverse-Laplacian transport with a fitted two-phase periodic drive. Estimate coefficients with sign and range constraints and select by early relative discrepancy plus a dimension penalty. This choice is explicit prior information about [the public family](https://github.com/ru1ch3n/PDE-OBS/tree/main/src/pdeobs/pdes), informed by earlier results. It uses neither a provided family ID nor the true parameters. The frequency penalty on the initial amplitudes reflects the shared construction of the fields.

Use Gauss–Newton steps with a finite-difference Jacobian to fit the coefficients jointly with the initial state across increasing resolutions. Fit the flux model first with early readings before steep fronts develop. Its final propagation uses adaptive substeps on the full grid, quadratic flux in conservation form, a low-pass cutoff and exponential damping. The other branches use heat propagation, split reaction and diffusion or a periodic vorticity step. These solvers implement physical priors, not four trained neural networks. Hold historical frames 9 and 10 out of the initial parameter fitting. Profile the integer age at each independent query over frames 11 through 18 with 33 pairs. Keep the nine previous changes as a consistency check. No other query is used.

For the next update use the 388 entries at each of 1, 2, 4, 6, 8, 9, 10 and the 75 current observations. Give current entries weight 24 in the squared objective. Form the regularized normal matrix and project the fitted displacement onto the hidden response derivative. Limit its RMS to .45 times the uncorrected response RMS plus .00001 times the measured change scale. The current-only ablation still uses the historical fit and its regularization. The history-only ablation keeps the original age selection. The eponymous Posterior is a deterministic local ridge update with no guaranteed statistical calibration. Tangent derivatives are shared among the controls. There is no use of interior data at test time. The separate historical exposure in development is described in [H177](REPLAY177.md).
