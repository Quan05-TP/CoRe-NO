# Additional test of cross-mode transfer

The primary modal model estimates a complex pole for every sine/cosine pair. It has no transfer between different pairs. This test adds such transfer without changing the spatial encoder, source data, observation sites or number of trainable parameters. It is a diagnostic agreed before the target scores, outside the main hypothesis family.

For one query and one candidate let $Z$ be the five rows of centered latent states, each with ten coordinates. Use the main model's regularized independent rotation-damping blocks $B$. With $X=Z_{0:4}$ and $Y=Z_{1:5}$, use row-vector dynamics. Compute

$$
U = X^\top(XX^\top+\gamma I_4)^{-1}(Y-XB),
\qquad \gamma = 0.05 + 0.25\|X\|_F^2.
$$

The unrestricted $U$ minimizes $\|Y-X(B+U)\|_F^2+\gamma\|U\|_F^2$. The four-transition solve only supports directions excited in this history. We then remove all two-by-two diagonal blocks of $U$ and use $A=B+U_{\rm off}/(1+4\|U_{\rm off}\|_F)$. This further restriction is a stabilization heuristic. The perturbation has spectral norm at most 0.25, giving a two-step amplification bound of $1.25^2$ before spatial readout. The effective pole phase is in radians per recorded frame. Without a known spatial scale or dispersion relation, it cannot be interpreted as unique physical propagation speed.

The candidate score uses the new residuals and the interior projection and conditional noise maps use $DA^\top$ and $D(A^2)^\top$. Coupling changes no other terms. The paired control executes the same numerical path with coupling disabled. Both arms train from scratch on H9 and Target with the early-stop recipe and common random numbers, 96 fits. No target-based selection. Main comparisons are coupled versus block diagonal for the source-selected actions and for step 512, plus each versus its untouched analytic prior. As a check on evidence from the other experiment, report coupling versus the more accurate of shrink and static from EARLY.md. Require that the prior tensors agree. Report seed and condition uncertainty as descriptive only. Compare both controls freshly trained here, since equivalent rounded operations can diverge after many updates.

Run the supplement after the earlier workstation jobs with `python -Bu -m observatory.coupling ROOT`. Save its printed digest. Run `python -Bu -m observatory.coupling_score ROOT MAIN_REPORT OUTPUT COUPLING_DIGEST EARLY_DIGEST` after the primary audit. Never reuse these results to change the H10 primary tests.
