# H45 results on the H43 and H44 cohorts

**Decision. Keep the earlier reference.** Evolve improves on a direct
head and Trace. It fails to improve on the strongest practical reference
or the strongest replay on any replicated panel under both clocks.
The two archives are follow-up diagnostics. They do not constitute a
new blind test. See the [predeclared plan](PLAN.md).

## Paired comparison

For each panel, divide mean per-window spatial RMS error of predicted
change by the same quantity for a prediction of zero change (Hold).
Lower risk is better. A gain is 100 times one minus the ratio of the
two risks. Aggregate risks first, then take the ratio. The two-system
average weights sound 1/2 and the two porous planes 1/4 each. Each
plane comes from the same 12 simulations. The four rooms carry
the acoustic replication. The support of an interval on four rooms
is limited. The [resampling code](paired.py) couples seeds, and
couples simulations across planes, using 10,000 draws and reselecting
the minimum per panel in each draw. The conservative reference can
choose a different method per panel. This is a retrospective envelope.
Individual fixed comparators appear in [paired.csv](report/paired.csv).

| Panel | 270 s risk | Best reference | Gain % | Paired 95% interval | 32,768 steps gain % |
|---|---:|---|---:|---:|---:|
| H43 public, five with replication | 0.9009 | varies | -2.73 | -3.70 to -2.03 | -3.08 |
| H44 sound | 1.0388 | Resolve.HighBand | -5.90 | -7.45 to -3.65 | -5.52 |
| H44 porous center | 1.1910 | Hold | -19.10 | -24.90 to -11.17 | -18.39 |
| H44 porous boundary | 1.1203 | Hold | -12.03 | -18.35 to -6.24 | -11.00 |
| H44 two systems | 1.0972 | varies | -10.78 | -13.53 to -7.78 | -10.16 |

Across the two archives, 14 panels have repeated units, including
six synthetic conditions. Evolve passes both clocks against Trace
on all 14, against the older nominees on zero, against the best
same-observation replay on zero and against the practical envelope
on zero. A pass requires all eight positive paired seed gains and
a strictly positive lower confidence bound under both clocks.
The panels do not count independent physical systems. See
[decisions](report/decision.csv) and [all estimates](report/envelopes.csv).

## Where the loss arises

H44 pairwise gains under the 270 second clock are below. The neural
references here are the implementations adapted for this experiment.
Replays have exactly the selected observations. Other fixed protocols
share the reading count, and can use different positions and times.

| Reference | Gain % | Paired 95% interval |
|---|---:|---:|
| Trace | +39.46 | +35.18 to +42.77 |
| DeepONet | +8.86 | +6.31 to +11.29 |
| Conv | +6.01 | +3.99 to +8.14 |
| Fourier | +5.10 | +3.13 to +7.26 |
| Attention | +0.75 | -0.53 to +2.43 |
| H44 Resolve.Learned | -4.13 | -4.99 to -3.09 |
| Best replay on Evolve's own input | -4.52 | -5.46 to -3.60 |
| Full adaptive kernel regression with cap 2 | -7.78 | -10.76 to -3.15 |
| Ridge with cap 2 | -9.39 | -12.25 to -5.38 |
| Hold | -9.72 | -12.49 to -6.04 |

* The learned mixture improves by 1.85% over its direct-only head
  but loses by 6.85% to the statistical mixture alone. Even that
  statistical predictor has risk 1.0268. Making the second purchase
  depend on the first gains 0.033% with an interval of -0.029% to
  +0.095%. The best fixed route per panel wins by a small margin.
  The current policy cannot explain the deficit by itself.
* Dropping the wave contribution worsens overall risk from 1.0972
  to 1.1001. Reversing its sign improves risk to 1.0937. On sound
  alone, the three risks are 1.0388, 1.0406 and 1.0387. There is no
  strong evidence for accurate signed wave transport here.
* [Prediction direction](report/directions.csv) has pooled cosines
  0.204, 0.142 and 0.067 for sound, center and boundary respectively.
  Among positive excess errors over Hold, 79.0%, 77.3% and 75.5% of
  the excess magnitude comes from forecasts with nonpositive inner
  product with the true change. The best scalar multipliers for
  squared error using the test outcomes are 0.377, 0.204 and 0.124.
  These diagnostics point to wrong direction and excessive amplitude.
  Per-example multipliers require the answer and are excluded.
* [Confidence](report/calibration.csv) predicts a win over Hold
  84.75%, 85.66% and 81.25% of the time on average. Actual rates
  are 39.10%, 41.92% and 38.68%. Ranking AUC is 0.468, 0.584 and
  0.495. Keeping only the top tenth by confidence gives Hold-relative
  skills of +0.52%, -17.93% and -25.11%. A confidence threshold
  cannot currently support the proposed recovery certificate.
* The [influence audit](report/influence.csv) finds 121 Arrival and
  17 Multi rows with zero observed level scale and nonzero target.
  Large target-to-scale ratios make the original normalized least
  squares fits unreliable. The eight capped controls bound training
  responses while preserving calibration targets. The original
  estimates are retained. A win over an unstable unbounded reference
  is weak evidence.

## Reproduction

The [return record](return.json) contains the source, device, model,
prediction, analysis and table hashes. The score archive SHA-256 is
`14e34707f23629a31caf96022f6023c33e0c6831363b5167cd21e5938f71abe9`.
[Verification](verify.py) checked 96 fits, 400 output files and eight
distinct A800 devices against the prior input and training receipts.
[Local analysis](results.py) rechecked both original returns, 175 and
284 compared columns respectively, all training sequences and both
budgets. Run `results.run(work, originals, archive, sha, repo)` with the
H43 and H44 result directories mapped to keys `h43` and `h44` in
`originals` and the destination `kernel45` in `repo`. The two
[clocks and inference costs](report/costs.csv) are reported separately.
The same training trajectory appears for each archive and output
variant. Counting each row as a new fit would overstate the budget.
