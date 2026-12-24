# Locked perturbation trial

[Motivation and splits](PAIRED_FIELD.md). The new test group has
never been used for model selection. Pulse generation and collection
of hashes, including the pre-intervention uniqueness test, precede
model fitting. Public response data remain separate.

## Enrollment

Order [four histories](quartets.py) as broad negative, broad positive,
narrow negative and narrow positive. A normalized Hadamard transform
of these four outcomes has four orthogonal parts. Component 1 is
half the sum of both signed effects. Component 3 is half their
difference. Thus changing only the sign of the difference is a useful
negative control for sensitivity to excitation scale. Any dependence
of a prediction on the companion at inference is a protocol violation.
Test histories follow lags 3 and 7 and two widths on every block. All
eight windows stay together during resampling, as do all 16 output cells.
There are 256 independent starts and 2048 windows.

|Training data|Count|SHA-256 of ordered ledger|
|---|---:|---|
|Fit|1536|e6065cdbb9ed0eb78bcd426d461b3c6727c9411eda1a4b1676b0c4de16579c7b|
|Development|192|accc60619a27faf7fe5320eb8a6dd2b20ff3be5f727aff2b2ddc87342f231602|
|Screen|192|8922b7395e67b0d0b81cc910ba4cda990eb547a954f321630351394aa99d5cae|
|Reserve|256|19732614916405b5b0a51e032775c4fad5034cc1ab093dfdb7424e72f9d6aa45|

All fitted procedures share each identical batch of 24 four-member
groups for a seed, including time offset, placement and reflections.
Each history gets exactly 75 scalars. Every network has three hidden
layers of 160 units, a 203-output fully connected last layer and the
same initialization. Unused outputs remain dormant. AdamW, cosine
schedule, 8192 updates and an independent cutoff of 82 single-thread
process seconds. Include scaling, data slicing, validation every 256
steps, copying candidate weights and optimization. Keep the best
pre-cutoff checkpoint on the sum of the pooled ordinary RMS skill and
signed MSE skill on the development set. Train through both thresholds,
report overhead, prohibit late timed checkpoints. Report the mean
over the four reflected queries of that same reader, and also the
identity input. The few asymmetric readings are completed from a
later retained frame at the same site before or at the cutoff.
Charge each model the same complete set of simulations and show its
own fitting and inference cost. Fixed step and fixed time check
different potential confounds. Do not infer equal FLOP count.

* Direct uses ordinary center RMSE. Anchor uses ordinary center and
  strip RMSE. Contrast and Motion add separate opposite-sign
  supervision with weights .20 and 1.2 to the center-only task.
* Equal uses opposite-sign supervision on the center with the ordinary
  joint objective. Flat also uses temporal changes. Transfer uses both
  temporal and spatial scale weights. Each treats the two widths
  as separate paired contrasts.
* Reach estimates the two nontrivial signed effects with relative
  weight .42 on the scale interaction. Balanced sets it to .65
  and the total expected contrast cost to 1.05. Untied removes the
  matching of intervention widths for the Reach loss. Flip reverses
  the interaction label. NoPhases discards the auxiliary temporal
  terms. NoBands drops the spatial reweighting, and **Front** triples the
  weighting of temporal quadratures before normalization. All retain access to the unchanged histories.
* Hold has zero forecast at zero inference cost.

## Decision

Front is the nominated method on both arrays. A preliminary
single-seed 4864-step screen with the full groups found contrast
gains of 5.31/4.45 points on long/short versus 4.92/3.66 for Balanced,
 5.06/1.22 for Reach
and 4.11/2.63 for Transfer. These are discovery results. All controls,
including the best full-profile forecast and zero effect, remain in
the final comparison. Do not replace the nomination after seeing
reserve answers.

Primary test is mean squared error of signed effects pooled over
lags and widths, each layout separately with reflection averaging.
Also test the difference of responses, ordinary mean window RMSE and
the prespecified equal-weight joint development criterion. State
whether the best ordinary baseline is beaten in addition to impact,
and report all individual lags, widths and spatial projections.
Bootstrap 10,000 times within grid and injection age, reselect
the strongest competitor on every draw. Require both fixed-time
and fixed-update estimates to beat every rival on both layouts,
including across all eight paired seeds, and positive lower bounds
of two-sided 95% percentile intervals for a stable superiority
claim. A distinct, weaker comparison is against the zero effect.
Report power, alignment, ordinary loss and relative error even for
adverse outcomes. No data here support unconditional identification
of the hidden state. The independent [unseen sign](INTERVENTIONS.md)
test illustrates an exact obstruction.

~~~sh
python -Bm unittest transfer24.test_quartets
python -Bm transfer24.response_trial OUT prepare
python -Bm transfer24.response_trial OUT 0 1
python -Bm transfer24.response_trial OUT validate
~~~

Use workers with disjoint residues modulo the worker count. The
[code](response_trial.py) checks the exact training bytes used in
this run. New simulations carry their own process times in the ledger.
An independent rerun must pin its own generated ledger and verify
the identities and deterministic content before comparing.
