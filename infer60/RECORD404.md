# H403–404 · Can the inverse move with the learned operator?

[Initial study](RUN393.md) · [Derivative test](deriv403.py) · [Numerical checks](probes403/proof.csv) · [Implementation](engine404.py)

This is exploratory. We already opened the scores for H390 in H393. Reuse the eight fixed initializations from H391 and exactly the same inputs, with the same speed parameterization, profile residual, continuation schedule and final H392 decoder. The primary extension here is **implicit**, evaluated against the previous signed method, its time-matched profile and all other non-oracle controls. Retain both the fixed and midpoint variants even if weaker. No claim of an additional blind test.

Let $C$ map row images to standardized histories, $R=(CC^\top+sI)^{-1}$, $X$ be unpaired exemplar images and $Y$ the observed recordings. Align the distributions of $S=X(I-sR)$ and $Z=YC^\top R$ by the mean squared difference of sorted signed local responses to twelve shared filters at a refresh. There are twice as many recordings as exemplar images. Each sorted simulated scalar matches two consecutive sorted recorded scalars under equal empirical mass. Preserve the within-pair variance, since it now depends on the unknown operator. Use the power of the corresponding recorded pair means with a floor in each local band and freeze that scale, the whitening and $s$ for differentiation.

For loss derivatives $D_S,D_Z$, write $Q=D_ZR$. The differential $dR=-R(dC\,C^\top+C\,dC^\top)R$ gives

$$
\nabla_C L=sR(X^\top D_S+D_S^\top X)RC+
Q^\top Y-(Q^\top Z+Z^\top Q)C .
$$

The first term differentiates the reblurred exemplars and the remaining terms differentiate the migrated measurements. The old direction $X^\top D_S R C$ holds the decoding map fixed. The two directions need not agree. Compare fixed, implicit and their arithmetic midpoint. These three variants use **the same** refreshed gradient construction, including computing the directions they discard, and the same pullback budget. Draw an approximate top ten left basis $P$ using randomized range finding. Form $L$ by stacking $P^\top$ and six independent normal rows projected onto its orthogonal complement then divided by $\sqrt{6}$. Conditional on $P$, $E[L^\top L]=I$. Thus $L^\top L\nabla_C L_{\rm loss}$ is unbiased for the matrix gradient at that refresh, before nonlinear rescaling. The actual normalized, time-lagged Adam step is not unbiased and need not be descent. Refresh every 40 updates, with 16 measured and 16 operator probes per iteration, two adjoints and four 240-step stages. Rotate branch order by medium. Record actual time.

The float64 check differentiates eight smaller matrix problems with arbitrary fixed output cotangents. Relative disagreement with autodiff is below 3e−15 and directional finite-difference disagreement below 5e−9. This checks the algebra, not the full solver. Operators remain non-unique whenever invariances of the source distribution and observation map survive. The physical forward response, the scalar transport loss, the recovered source and the actual speed must be scored separately.
