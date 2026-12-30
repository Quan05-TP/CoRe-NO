# When does buying an additional history matter?

This is a separate calculation on a specified family of exact weak solutions of linear advection. It does not use the three H66 products, their predictions or labels. The H66 primary test and its success criteria stay fixed in [the contract](CONTRACT66.md). All computation takes place on the supercomputer.

## Frozen comparison

Use the same 27 pilot addresses, six options of 48 additional readings and centered last change in a four by four square as H66. Study gaps 14 and 4. Draw a path uniformly from the 160 direction and signed speed pairs of [the reader](brackets66.py). Draw a sign uniformly from both signs, independently. Draw one threshold uniformly in $[-8,8]$. The field is
$$
u(r,t)=s(\mathbf 1\{d\cdot r-vt\ge\tau\}-1/2).
$$
Neither wave direction nor phase, sign or speed is included in a packet. Include the inactive cases. All contrast losses use the unsquared RMS norm. Divide the aggregate risk by aggregate RMS truth. Use exact integration over constant pieces and deterministic numerical bounds on the resulting convex problems. No transfer claims or statistical intervals will be based on this census.

1. Compute the prior-optimal adaptive choice, best constant layout, uniform choice, and an independent choice with exactly the same layout probabilities as the adaptive one. Compare against the action minimizing residual squared error, the probability of a wrong path classification and the chance of remaining unable to determine the response exactly. For each, allow an optimal final reader for the unsquared loss. Resolve ties in layout order. Report also the pilot-only lower limit and the probability of having a unique response when the path remains unknown, and vice versa.
2. Check resolved and unresolved second moments in the known-path calculation independently against [the implemented address table](layer66.py). For the unknown path, quantify the extra ambiguity in the response and determine how much is attributable to uncertainty in the path by supplying the path as a diagnostic oracle at both stages.
3. Evaluate the actual learned Intercept and its four ablations at both frozen H66 endpoints over the same prior. Keep the same eight paired slots. Separate the cost of a suboptimal purchase with the optimal conditional reader from the cost of suboptimal reading after that purchase. Also evaluate Interleave, NoFront, Gradient, ProfileMedian, AKR, Trace and zero on common Intercept packets. Give the fixed Interleave reader the six fixed and randomized policy controls too. Use no retraining. Give learned methods access only to their own numeric readings. Treat the prior-specific optimizer as a reference with additional information. It knows the exact data-generating distribution.

## Computation

A response is a signed 16-vector with the spatial mean removed. Partition the threshold interval at the projections of every candidate, pilot and query. The posterior atoms conditional on each distinct packet have weights proportional to interval lengths. The joint distribution is exact up to floating point arithmetic. Selection among six alternatives after seeing the pilot can be optimized separately at each pilot because the pilot is a function of every final packet. No extra history or sign reaches the decision. Every randomized purchase is a convex combination of deterministic purchase risks conditional on this pilot.

Within a final packet let $p_i$ denote conditional weights, $y_i$ the responses and $f(x)=\sum p_i\|x-y_i\|_2$. A geometric median lies in the convex hull by nonexpansive projection. Use the modified Weiszfeld iteration, merging repeated responses, with the smallest-norm subgradient at coincidences. For any trial point $x$ and subgradient $g$,
$$
  f(x)-\max_i g^\top(x-y_i)\le\min_z f(z)\le f(x).
$$
The left inequality follows by minimizing a supporting plane over the hull. Divide by four for the RMS norm. Weight lower and upper endpoints by packet mass, then minimize each bound over actions within a pilot. Report the spread. This brackets Bayes risk even when the exact minimizing action at a tie is uncertain. The squared-error policy uses conditional means only to rank actions. Its final reader is still a geometric median. Maximizing path identification uses the sum of largest path masses within each packet. Path means the discrete pair of direction and signed speed. It excludes the nuisance amplitude sign and threshold.

This test can show a decision limit within this explicitly chosen family. It cannot establish that a real physical field follows a single moving discontinuity or that an optimizer using this prior can be deployed without a distribution assumption.

## Numerical checks and identifiability

The cluster calculation integrated 29,140 constant pieces for distance 14, and 50,132 for distance 4. There were respectively 1,024 and 1,820 distinct pilots without the path. The largest relative-risk bracket width across all alternatives and path conditions was below 1.2e-10. A separate conditional CDF formula for resolved second moments agreed with the implemented occupancy tables to 1.12e-16. These are numerical tolerances. They do not account for any uncertainty about the prior or the validity of the physical model.

| Decision with optimal final reader | Distance 14 | Distance 4 |
|---|---:|---:|
| No purchase, 27 measurements only | 0.865141 | 0.785591 |
| Uniform layout | 0.631792 | 0.386558 |
| Match optimal layout frequencies but ignore the pilot | 0.625820 | 0.376572 |
| Maximize correct path classifications | 0.604076 | 0.345318 |
| Maximize probability of a uniquely determined response | 0.578136 | 0.351129 |
| Minimize conditional variance | 0.559457 | 0.308997 |
| Best fixed layout | 0.599639, Long | 0.337293, Angular |
| Minimize unsquared RMS risk | 0.547477 | 0.307687 |
| Supply the path to both stages and minimize unsquared RMS risk | 0.439385 | 0.262705 |

At distance 14 the loss-optimal decision reduces risk relative to the best fixed layout by 8.70%. Under this decision the exact path is unique while the response is ambiguous on **22.64%** of the prior mass. Conversely a unique response coexists with multiple paths on **34.63%**. These latter cases include flat responses. Uniqueness is relative to the specified discrete paths and continuous threshold, up to sets of prior measure zero. The classification policy cuts path error from 30.81% to 20.74%, yet has larger response error than even the best fixed layout. The squared and unsquared choices differ in value as well.

A concrete case uses distance 14, Old, path 41 with zero-based indexing in VECTORS and positive sign. Thresholds −0.18919549565046406 and −3.310804504349536 yield 75 identical readings. The discrete path is unique in this packet. The centered changes differ by RMS 0.935414. Every single-valued decoder has worst-case RMS error at least 0.467707 on this pair, by the triangle inequality. The bound is local to this packet and does not imply the same lower bound in expectation.

## Running this audit

Use the H66 cluster workspace, the same module search paths and a CPU allocation. Run the following in order. The final call needs the registered order hash that binds all the fitted models. The first two do not consult those models.

~~~bash
bash "$SRC/infer60/run_front66.sh" "$RUN" theory
bash "$SRC/infer60/run_front66.sh" "$RUN" base
bash "$SRC/infer60/run_front66.sh" "$RUN" evaluate "$LOCK66"
~~~

[Prior integration](front66.py) · [held weights and paired comparisons](front_read66.py). For any learned reader and policy, subtract the conditional optimum under that policy from measured risk to quantify final reading error. Subtract the prior optimum from that conditional optimum to quantify selection error. Both are excesses in the same loss units. Matched draws for a learned policy use its own slot-specific probabilities. The CPU audit uses all unique packets without sampling, in batches of up to 256. Its numerical inference may differ slightly from GPU inference.

## Blind-to-this-prior source-trained reader

These are [aggregated results](front/summary.csv) over eight paired initializations. This is a mechanistic example exactly inside the set of assumed directions and velocities. It does not constitute another independent physical system. Neither the prior-specific optimal layout nor the optimal decoder acts as a parity baseline in the public-field test.

| Gap 14, quantity | Time budget | Fixed updates |
|---|---:|---:|
| Interleave with Intercept | 0.757585 | 0.758892 |
| Optimal decoder on the same Intercept purchases | 0.644670 | 0.649834 |
| Excess from selection relative to the known optimal pair | 0.097193 | 0.102357 |
| Additional excess from decoding | 0.112916 | 0.109058 |
| Interleave under a frequency-matched random layout | 0.756966 | 0.757952 |
| Interleave under the fixed Long layout | 0.726976 | 0.724594 |
| Interleave with the known-prior optimal design | 0.699054 | 0.694881 |
| NoFront with Intercept | 0.966295 | 0.970602 |
| H53 Gradient with Intercept | 0.967798 | 0.985187 |
| H65 ProfileMedian with Intercept | 0.964907 | 0.963608 |
| Trace with Intercept | 1.001631 | 1.001584 |

Explicit order-based decoding helps substantially for these aligned discontinuities. The selector still loses to the fixed Long purchase, and the gap to the best prior-informed decoder remains large even under the prior-optimal design. A difference in optimal decoding costs is a property of an observation experiment. A particular imperfect decoder may realize a different gain. At gap 4 the learned combination has risk 0.564166 / 0.558184 and the frequency-matched comparator 0.563161 / 0.559255. Changing the clock changes the direction of the latter comparison. See [per-seed values](front/paired.csv) and the [main physical evaluation](field/outcome.json).
