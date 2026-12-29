# Exterior gradients | A final replication after frozen transfer

The [previous four-task experiment](report/transfer/decision.json) failed. In Gravity the low-frequency spatial alignment at pitch 1 was 0.31 under Origin, compared to 0.61 for OddGraph. On Phase and Shock a flat change won. These results motivate a change to the representation of signed directions. This is a new cohort within known families. Treat the tests on this page as an outcome-informed follow-up. Do not modify any previous result.

## Records and tests frozen before collection

Use all seven panels and all three distances from the same 27 + 48 design. No replacements or record selection based on observed values. Time coordinates and field semantics are unchanged.

* Phase, Forced, Shock and Gravity use [the same four files](TRANSFER.md) at the 96 rows immediately preceding the previous 96, covering 3558–3653, 1475–1570, 438–533 and 438–533 respectively, local zero-based indices. Preserve the seven frames, channel and centers, 1,440 views per panel per distance. Each record stays intact during resampling.
* Maze uses all 100 episodes of training chunk 4, frames 94–100 and 2,700 views per distance. Plume uses rows 16–23 of the 20 test files of Origin, 2,400 views per distance, grouped by file. Use their earlier indexing, cadence and extraction. Check all identities and hashes against the expanded history including the first PDEGym transfer. These are new rows, not new source files or unknown laws.
* Rolls uses the same controlled solver as Origin with pairs from Ra {41000, 67000, 102000, 141000, 189000, 209000}, Pr {0.92, 1.51, 2.39, 3.63}, two starts per pair with seed 39150671 + 1811 i in lexicographic order, and the same two required mesh checks at 5%. Group the 3,456 views per distance by parameter pair.

Primary equal weighting for the six equation groups. Maze, Plume, Rolls, Phase and Forced each have weight 1/6, Shock and Gravity 1/12 each. Also report the first three, the four PDEGym tasks as previously weighted, the six public panels with equal equation-family weights, and all seven tasks equally. Keep [the same gates](PATH_METHOD.md), two common training clocks and eight seeds, with paired cluster draws using seed 9104298. Acceptance here also requires stable evidence in at least two public groups, excluding the controlled Rolls group from the count of supported systems. Original test scores take precedence for all earlier claims. Use all 66 readers and add at most eight, always using their existing source banks and seed schedules. For the new frozen reader compare the new policy with previous trained policies on the same simulation training labels. Nominate both before any pilot or optional measurements are used. Keep every observation choice within the same six supports and all cost checkpoints unchanged. Test IDs and simulation coefficients are forbidden inputs.


## Intervention fixed before pilot

The nominated reader is **Gradient**, the nominated selector is **Slack**. The other seven new readers and three other new selectors are contrasts. Keep all 66 existing readers, all 32 prior learned selector recipes (refit for the new reader) and all analytic selectors in the same envelope. The primary distance is 14. Use the 78 s and 16,384 step reader cuts and 24 s and 8,192 step policy cuts for each of eight seeds. No extra trials on these test records. Reader and decision training see independent synthetic banks. Compare all readers on the same Slack purchases and the same Even layout. Evaluate selectors with the same frozen Gradient.

A retrospective diagnostic on the **earlier** results used exterior finite differences at t=0 and t=−1 on the Even layout. The least squares spatial plane alone gave about 0.497 in Gravity, compared with about 0.94 for Origin. It did poorly on waves and on phase separation. It is included in full as RawPlane for the spatial score. Gradient uses only the paid inputs to decide how to blend that direction with a common-sign, multiple-radius posterior. See [code](gradient.py) for constants. Level smoothness, relative speed and the second difference of the pilot are empirical proxies. They are not an observability certificate. The directly affine limit has separate support. The common offset remains a learned quantity for all eight readers including RawPlane.

Slack uses the two triangle slacks between the same simulated target and the predictions made after two alternative purchases. It learns 30 conditional nonnegative means and then projects the 15 signed differences onto six utilities. This preserves the units of the measured loss and cancels any additive error shared by the actions. No alternative outcomes enter inference. Compare to the earlier Exchange, Fraction, Reserve, CrossGain and Floor rules, among others. The new component is the paired nonnegative prediction target, with a common motion constraint and complete-graph projection. The triangle bound and projection by themselves are standard and already appeared in earlier rounds.

The family-wise weights, samples and confidence gates above apply without changes. A failed replication remains part of the record, even if a new comparator is stronger.


## Post-seal attribution plan

Keep this analysis separate from the primary tests. After the predictions are fixed, replay the unchanged Gradient checkpoints in the original batch order. Require agreement with every sealed prediction. The prediction can be decomposed into the centered plane $p$, the centered learned fallback $f$ from the same checkpoint, and zero, with nonnegative weights $c,r,1-c-r$. Let $L(v)$ denote the per-window RMS distance from the centered truth $y$. Then

$$
L(0)-L(cp+rf) = c[L(0)-L(p)] + r[L(0)-L(f)] + J,
$$

where $J=cL(p)+rL(f)+(1-c-r)L(0)-L(cp+rf)$ is nonnegative by convexity, up to rounding in the final packet. A positive $J$ can result from cancellation. It does not establish that the switch identified the right component.

Compute the exact closest point in the triangle with vertices $0,p,f$ by checking the three line segments and the orthogonal projection onto the plane whenever it is feasible. Near-singular projections fall back to edges. This is a diagnostic that knows the answer. It can quantify the available headroom within two learned or constructed directions on each realized case. A large error even with that privilege diagnoses a candidate-space limitation. A large gap between realized error and the triangle bound does **not** imply a better selector can infer the optimal coefficients from the pilot.

Also report signed switch contributions for $c$ above and below one half, and the difference from a hard assignment with the same overall selection frequency. The latter covariance at the population level may include between-panel and between-seed effects and uses an unweighted rate for the hard switch. The [per-reader acquisition replay](gradient_effects.py) separately computes action frequencies *within* each seed, gap, panel and bootstrap draw. Compare the observed advantage against Even with the advantage caused solely by a different frequency mix. Pair all confidence draws as in the main report. No diagnostic can replace the chosen prediction, selector, controls, or primary endpoint.
