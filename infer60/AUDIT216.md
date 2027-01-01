# H210–216 · Numerical checks before scoring

[First fine predictions](probes210/sealed.json) · [Development times](probes211/cost.csv) · [Development scores](probes212/summary.csv) · [Original numerical probe](probes214/audit.csv) · [Replacements](probes216/audit.csv)

The higher-resolution variant completed all 184 blocks with zero recorded failures. This is a statement about execution. A separate invariance check failed on a manufactured example before any challenge scores were computed. The 72 open development blocks finished without a recorded failure. On the first half of the already opened smooth Burgers trajectories the earlier narrow and wide solution achieved .00453, while the higher-resolution PRESS rule scored .61843 despite a median deletion fit of .00117. On H204 Cascade the corresponding errors are .99226 and .38337. Exterior discrepancies alone can be quite misleading when extrapolating across a spatial gap.

## Independent checks

* Direct elimination versus a dense joint solve has maximum absolute discrepancy 1.2e−16. Including initial-condition compensation agrees to 5e−16. The 33 grouped deletion predictions agree to 3.6e−12 with explicit refits of complementary submatrices of the same synthetic regularized covariance. These checks test the identities, not the adequacy of the estimated covariance.
* At grids 64, 128 and 160 the analytic symbol derivative agrees with central differences to scaled discrepancy 2.0e−9. The constrained kriging weights agree with a separate indefinite augmented solve to 5.2e−7. The centered variance ratio agrees to 1.3e−8.
* The temporary matrix `err` in the original H208 uses a row instead of a column in a mean correction. Its only use is a centered trace. The difference is of the form 1vᵀ − v1ᵀ, annihilated by double centering. For a **full covariance** use Y − RFᵀ − FRᵀ + RMRᵀ as in [the audit](audit214.py). The earlier temporary array must not be used for such a purpose. No predictions use it as a full covariance.

## Failed invariance probe

The stress case replaces both the second request and a different history in a batch of two. For H206 the maximum difference of 32 outputs was .00057844, exceeding the 1e−7 tolerance. [A second probe](audit216.py) isolates the cause. Substituting unrelated requests with histories held fixed gives zero observed difference. Changing a peer history changes its inferred equation, hence the width of a grouped numerical fit. Running the first history alone also changes the result. Both phenomena are consistent with a numerically sensitive sequence of finite-difference Jacobians and batched solves. They do not demonstrate the particular floating-point operation responsible. The development and prediction arrays from both grouped fits are preserved.

H215 repeats **every** trajectory for both resolutions using one history at a time, with the same two separate requests. This changes the compute needed for those branches. On both retained configurations all five probes, including replacement and singleton replay, produce identical predictions and diagnostics. This is limited numerical evidence and not a proof about every possible history. The batched branches remain as diagnostics. They cannot supply primary decision features at deployment.

| Record | SHA-256 |
|---|---|
| First fine seal | `80a39d00a33779fba0a06a141a0867d434885344f06ad0ab982551a67547f1c9` |
| H210 archive | `9effcf5a94bc36c40c941037f8797e98e926c88d2a16691adcf6dff412cf19a6` |
| H211 archive | `bebc3d78ad1ccdadcec5212b10cde8c697205b7fa21a5fe01849338e2f715187` |
| H212 archive | `566075fae821aeb4eb60b406b036b73cf14a83d5824353aafd7093a1e4e13b77` |
| H214 archive | `82c02fc9263be306388bdaaf0b7370ece6255193d16be63f0753b38c0e3c14bb` |
| H216 archive | `de15ce64fd601814a726f110c35ee79f465bfab0da494db3dac0349f1d0a3c6f` |
