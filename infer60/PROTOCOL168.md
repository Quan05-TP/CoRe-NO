# H165–H168 · Replication and equal-opportunity transfer

[New trajectory reservation](RESERVE165.md) · [Preparation](prepare165.py) · [Input counts](survey165/census.csv) · [Priors](probes166/sealed.json) · [Inversion](restore167.py) · [Preliminary checks](dev167.py) · [Prediction code](predict168.py)

This decision is fixed after retrospective H163/H164/H167 and before applying the new estimator or opening any H165 answer. The prior 341-column pipeline has already been run, without scoring. It was fixed at H149. This study allows *trajectory-level replication with known simulator classes*. A match between the inferred parametric family and a simulator is a scientific hypothesis here. It cannot by itself demonstrate generalization to unknown equations.

## Data and locked inputs

The 800 recordings are not the 240 previous test recordings. There are 100 recordings per file, each with three requests. The 616 prior and cross-panel exact comparisons found no repeated full history, request, or combined input. No initial scalar field repeated from H153. All first four panels again have the same initial scalar fields per index. Joint resampling by index is essential. Both distances, both clocks, all eight source training replicas and all panels are retained. Data source, license and the upstream use of these files for training are documented in the reservation. No model in this study is trained on these recordings. The inverse problem is solved anew on exterior evidence in each case.

* Instrument digest `bbadca0305e1513d955c7c0babd9831346253d030fe5f36d9effde224e260dbd`
* H166 controls digest `0740abbdccbab75771f5ae3003cf49560b70e631c00ec6232010bcdf5ae393be`
* [Overlap](survey165/overlap.csv) · [Shared starts](survey165/initial.csv) · [Previous starts](survey165/starts.csv) · [History and baseline timings](probes166/times.csv)

## Identification and readout

Preserve the phase of a periodic field on the 128-grid. Use the [H164 observation fit](REPLAY164.md) with 60 hypotheses at six square bandwidths and ten combinations of generator and initialization. Fit the 4,060 historical readings by ridge with an intercept. A four-window fit predicts the fifth before the five-window refinement. Estimate a latent integer time separately for each request on the most recent pairs. No absolute time or names enter the estimator. Weight hypotheses by historical, fifth-window, present, pilot and level discrepancies. A hypothesis here contains a continuous fitted velocity and attenuation. It does not span arbitrary dynamics.

Let $Z$ be the complex generator, $P=\exp Z$ its one-step multiplier and $a$ the fitted initial coefficients. Relative to time $t-2$, the factors giving midpoint, final change and prior change are $P(I+P)/2$, $P(P-I)$ and $P-I$. The target uses $P(P-I)$ at the 16 unobserved cells, with centering. The current design stacks 33 centered midpoint entries, 33 current changes and nine prior pilot changes. Tensor entries include one redundant midpoint contrast. An identity noise term avoids a singular system. Stage layout, clock and update are fixed for all panels.

For fixed law and clock, write $A$ for the centered history design, $R=A^\top A+\lambda I$, $B$ for this query design, $C$ for the hidden design and $u$ for the observations. In real coordinates the update is
$$
\hat y=C a+C R^{-1}B^\top (I+B R^{-1} B^\top)^{-1}(u-Ba).
$$
The normal equations for a common ridge problem yield this expression by subtracting the old normal equation and using the matrix inversion lemma. The algebra assumes a fixed intercept removed from history and annihilated in $B,C$. Actual observations are linear transforms of raw readings with unequal covariance. Identity noise is a regularizer, not an assertion of physical independence. Nonlinear parameter error and unrepresented modes survive this solve. The conditional uncertainty is a sensitivity diagnostic.

The primary **H168_Restore168** takes the corresponding weighted prediction if the H167 reliability exceeds .5. This requires
$$
e_\mathrm{fit}/.003+e_\mathrm{held}/.012+e_\mathrm{now}/.30+e_\mathrm{pilot}/.40+
e_\mathrm{level}/.45+e_\mathrm{spread}/.60 < 1 .
$$
Otherwise use Trans_Attention117, the earlier best common reader. This is one deployment rule fitted to prior outcomes, with no panel selector. We test whether the same solver helps the original reader as well as 20 alternatives. All Same_ variants receive identical weights, gate, projected response and raw observations. When the gate opens they have the same prediction by construction. A tie among these rules is not evidence of unique superiority. The prespecified primary differs from the exploratory H167 rule with continuous weighting. We choose hard acceptance because small unconstrained leakage can hurt sharply nonlinear systems. Its earlier performance was close to the best observed variant, without claiming it was the minimum.

## Carbon High and control definitions

The fourth successful text consultation proposed using level-change coupling and the symbol for query-time conditioning. We implement a controlled version within the same spatial family. NoPhase discards the fitted history phase in the readout and uses regularized, evolved coefficient power to infer query phase. It keeps the inferred multipliers, clock, mixture weights and gate. The clock and weights still contain phase information. Carbon4 is the same power readout without the fallback. This does not implement the entire suggested quasi-linear model, nonlinear flux or separate continuous-wave basis. We do not accept the proposed numerical performance guarantees. The older spectral disks had low modes as well as their top radii. Time-independent offsets need not be in the dynamic kernel. The new experiments test the coupled features without that assumption.

**NoLevelUpdate** removes the midpoint rows only in the final correction. **ColdStart** refits after zeroing all initial rates. **WrongAge** substitutes the reflected age in the final evolution. **Invert** negates the accepted prediction. **NoAxial** removes both coordinate-quartic branches and recomputes the soft deployment rule. NoAxial, NoTransport and OneScale are interventions on fit choice and gate, not isolated architectural causal effects. The prior H164 label uses its stricter soft gate on the H167 candidate calculations. The projection variant uses H160 on the retained responses. It has no coverage guarantee.

## Scoring and hypotheses

1. The primary is the far centered-change ratio at gap 14 under the time clock, using the H161 formula. For each panel sum RMS errors over all requests divided by the sum of RMS truth magnitudes, average over the eight individual fits, then average panels equally. Full-change and near-gap results and the fixed step clock are sensitivity analyses.
2. Resample 100 recording indices and eight training slots jointly across all panels and methods for 10,000 paired draws with seed 16816973. Recompute each denominator, every method score and every pool minimum in each draw. Report any undefined draws. Compare to best one common and separate per-panel competitors in each pool. Use two-sided 95% macro percentiles and .025/8 tails for the eight panel comparisons. Approximate percentile intervals can be conservative or unreliable near tied winners.
3. Stable overall leadership requires positive lower bounds for *all* eight panels and both macro comparisons against all other columns. Separately report evidence that the new computation improves on the established 341-column pool, its common and separate winners, and on Trans_Attention117. Report the direct comparison to the 20 equal-solver alternatives. All three linear examples are a named diagnostic subgroup, chosen on H162, with all five others kept in the overall test.
4. For the six named interventions NoPhase, NoLevelUpdate, ColdStart, WrongAge, Invert, NoAxial compare paired macro scores using tails .025/6. Require positive lower limits for all six to claim the necessity of all these components. Do not use the negative controls to promote a different winner. Measure how much of the gain occurs on accepted and rejected requests. Report use, harm, improvement and concentration. Estimate under the declared historical assumptions only. Count identical observations, forecast digests, deployment opportunity and common solver blocks. Different source readers do not have equal total FLOPs.
5. Use separate prediction and scoring processes and publish a digest of all added forecasts before accessing H165 answers. A software or infrastructure failure may be repaired without changing method definitions. The original H162 result and the role of retrospective inspection remain explicit.
