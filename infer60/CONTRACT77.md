# H77 · Exterior replay with an unknown moving covariance

[Source reservation](RESERVE77.md) · [Implementation](compare77.py) · [Action and response replay](exterior77.py) · [Statistics](stats77.py) · [Reproduction](run77.sh)

## Frozen before purchases

Use **Hard77 with Pair77** as the sole primary pair. Nomination uses the two development screens on H76, with no additional training. The first screen reports 17 readers and 8 policies. The second adds cross-scored errors and family-balanced mixtures for 23 readers and 10 policies. These include proxy components, which are internal features, not exact replicas of older H75 estimators. In particular the development column Recover is an adaptive spectral contrast with the Measured mean. Compare the actual older estimators using the unchanged H76 suite in the formal study. H53 remains a frozen base estimator and an explicit alternative. Do not select a winner retrospectively.

Use the histories and times in the [reservation](RESERVE77.md) and [same current budget as H76](CONTRACT76.md). Each purchase receives the same history of 4,060 external scalar observations and 27 pilot scalars. After choosing the layout a reader may also see its 48 values. Audit all three alternatives offline, one at a time. Do not expose unchosen measurements, other batch members, hidden coefficients, system names or target values to the deployed model. This tests spatial choice among three packets at fixed times and fixed scalar type. No results on optimal time or measurement-type selection follow. Round observations to float32, then subtract rounded target frames in float64.

Both archives match upstream SHA-256. A prior H66 shock study used SIDA, a distinct archive. H68 used another medium and bubble configuration. These families are related. Neither a new file nor an out-of-distribution split for the upstream benchmark implies an unseen equation in our investigation.

* Source metadata SHA-256 `0721b0f3b3a6d0e432ddd17157f15948ae70838aada7bcb0501e8cde5a6530a3`
* Prepared input index SHA-256 `7c9ac9c93b6a038c5020972886668b92c073ef6a4e58170e9a5f0e04a438f98c`
* First training-screen archive SHA-256 `d3ed6a5bff0877e1bd4bbfb65d3a063b20e3745614d5157a73941682aa6405bb`
* Second training-screen archive SHA-256 `3ecc9cb8dbce99b84a2f93d216aff023b1abb3e45dbce0f43267a4b781451dba`

## Selection and recovery

Build a bank of 1,140 Gaussian joint laws on two consecutive increments. Vary spatial scale, aspect, transport direction, displacement, correlation sign and noise. Use model evidence on the 9 previous and 33 current increments, with a second model that removes the two offsets separately. Condition mixing weights on held-out-corner log scores. On the four exterior patches, replay all three actions at five earlier times, leaving each patch out of the prior that predicts its response. The actual current query never uses these exterior responses as if they were current hidden measurements.

Hard77 weights the 13 candidate contrasts by their inverse historical relative error plus a 0.06 floor, to power 40. Weight the 13 mean estimates separately with full-field errors and a 0.05 floor. Candidates include frozen H53, adaptive kernel regression, stationary spectral estimators, moving models and the zero response. Inspect the softer weights, gain corrections, elimination of time coupling, isotropic widths, no historical prior and alternative decision rules. NoRecord77 removes both historical weights and the motion prior. NoShift keeps both increment windows for scale inference and shares no cross-time covariance. Separate the two changes when interpreting effects.

Pair77 averages the capped exterior relative losses of six candidates with weight 0.65 and a normalized square-root conditional variance proxy with weight 0.35. Average the proxy with and without unknown offsets. The conditional-variance part assumes a known component for the posterior mean, excludes disagreement across components and targets squared error. Neither it nor the inherited H75 confidence measure is a calibrated guarantee on unfamiliar physics. No probability from the confidence measure is used to choose a layout.

## Independent units and duplicate records

At both gaps and before any optional measurements or internal fields were used in estimation, the 120 Vortex rows gave **80 distinct histories and pilot records**. Rows 0–39 pair exactly with rows 40–79 in that order. Keep all 120. Average paired contributions before aggregating normalized losses. Resample the 80 groups together across all methods, times and action frequencies. Also report all three main comparisons with original row weights, resampling each pair together. Verify the paired answers only after the prediction seal. The diagnostic tables for components, calibration and action frequencies are descriptive and retain all original rows. Recheck the coverage criterion with balanced weights if paired answers differ.

Drop contains 20 trajectories. Each of five droplet counts includes four cases crossing Mach and Weber regimes. Keep all four together and resample five blocks. Intervals are descriptive for this small finite collection. No unsupported independence assumption about individual frames, laws or simulation replicates is warranted.

## Tests and resources

Compare the full 83 readers on the purchased layout, 55 deterministic and three randomized strategies for the primary reader, and all 4,565 deterministic pairs. Report the H76 roster separately. The 15 new reader outputs and seven new decision rules are evaluated with a common candidate bank and checkpoints. Reuse 352 training checkpoint records, with eight paired seeds and both H76 stopping rules. Include latency for uncached and cached application on H74 development data. The main deployment, H53, AKR and Trace have different inference costs. Limit claims of matched compute to shared-budget variants. The historical output and pilot choice of any member must not depend on other batch members.

Use the H76 error definition, validation tolerance, full-increment guard, confidence criterion and panel-wise and average success rules including the single-rival comparisons, without relaxing them. Use seed 7736604 for 10,000 paired resamples and the 2.5 and 97.5 percentiles. Gap 14 is primary, gap 4 secondary. Demand a positive lower gain relative to the strongest alternatives and an upper full ratio of at most 1.01 for both training endpoints. Require a positive lower gain against every fixed and randomized placement control and improved loss when keeping the more confident half. Disclose ablations separately and do not take an unvalidated causal interpretation from a rank. Report every failure.
