# H26 results on exterior-only signed change

**Neither joint claim passed.** The [registered](DECISION.md)
pilot and `Observer.Flow.raw` won zero of the three external panels
and zero of the three signed-response families against the strongest
eligible alternative, at either budget. The same counts hold when
restricting rivals to the 118 matched readers. [Decisions](results/final/decisions.csv)
and [joint outcomes](results/final/gate.csv) include all three acquisition rules.

## Primary results

Numbers are percentage excess risk relative to the strongest current
rival for each panel. Positive values mean the nominee did worse.
A reference can change between clocks, seeds and draws. The external
statistic is mean per-window RMSE of 16 central increments. Within
a macro, normalize each risk by Hold first. The external weights are
25%, 25%, 50%. The signed intervention endpoint is a squared error
on the first quartet contrast with one third per family. These endpoints
have different units and are never averaged together.

|Panel|Best at 300 s|Excess at 300 s|Excess at 32,768 steps|
|---|---|---:|---:|
|Wave-Layer|Response.Free.raw|1.47%|2.16%|
|Wave-Gauss|Strong.SymWide.raw|1.62%|2.48%|
|Square|Hold|16.48%|15.52%|
|External macro|different per panel|11.04%|10.63%|
|strata|Strong.SymWide.raw|2.48%|1.99%|
|bumps|Strong.Intensive.raw|2.35%|1.99%|
|plume|Observer.NoClock.raw|0.43%|0.36%|
|Signed macro|different per family|1.57%|1.31%|

[Envelopes](results/final/envelopes.csv) · [all direct comparisons](results/final/comparisons.csv)
· [all eight paired seeds](results/final/replicates.csv) · [resolution and age](results/final/stratified.csv).

* The 95% intervals for excess external macro risk were [10.29, 12.24]%
  and [9.84, 11.73]% in column order. Restricting to the matched
  alternatives gives 10.92% and 10.54% point estimates. Against the
  better of the two Trace controls per panel the nominee instead reduces
  the macro risk by 21.07% and 20.71%. This narrower result does not
  establish superiority to the other methods.
* Signed excess intervals were [1.04, 3.26]% and [0.84, 2.76]%.
  At equal time the plume interval includes zero. The fixed-step
  winners on Layer, bumps and plume were Response.Wrong.adjusted,
  Strong.SymWide.raw and Observer.NoTransport.raw respectively.
* At 300 s the [external skill](results/final/public.csv) relative
  to Hold was +38.12% and +45.41% on the waves. On Square none of the
  [22 condition means](results/final/thermal.csv) improved over Hold
  at either budget. A source-only adjustment shrank that deficit to
  0.85% and 0.74%, without reversing it. The [clock correction](results/final/pace.csv)
  gave full weight to the native estimate for every Square prediction.
  Simply extending the fit has no demonstrated remedy for this failure.

## Mechanism versus field value

The [deep complex residual score](results/final/transport.csv) improved
for both wave panels versus phase removal and conjugation in all seeds
and at both budgets. Yet [path phase agreement](results/final/physics.csv)
versus a separately retrained NoPhase arm had intervals spanning zero.
At 300 s its mean differences were −0.00045 and −0.00037. The
registered joint wave mechanism test fails. A useful covariance of
the error does not guarantee a better conditional mean.

On Square, removing inter-band paths lowered the deep fine residual
cost by 0.00676 and 0.00592. The refitted NoBand comparison on the
last residual also had intervals including zero. The combined
[probability](results/final/value.csv) failed the central event test.
On Square its Brier loss exceeded that of a constant 0.5 forecast by
0.141 and 0.151. The event is a strict improvement over zero change.
No global statement of structural identifiability follows.

## Provenance and compute

As recorded in the [lineage correction](LINEAGE.md), Square comprises
eight other times on each of 22 H17 runs with a minimum spacing of
only 12 indices from H17. Only seed uncertainty is represented there.
The 768 wave starts are new within familiar archives. The 21,504
intervention rows are grouped by source file. See the [commitment](results/commitment/all_predictions26.json)
and [score receipt](results/final/receipt.json). The [independent audit](proof.py)
validated 180,780 rows including 7,080 paired comparisons, 840 envelopes,
50,700 condition breakdowns and 16,470 path rows.

There were 256 new fits consuming 21.43 summed GPU worker hours inside
the fit calls, with 99.47% mean sampled training utilization across
eight devices. Both checkpoints share a fit. [Times](results/commitment/timing.csv)
and [deployment costs](results/commitment/times.csv) are separate.
Across both layouts and clocks the average inference pass was 0.281 s
for Flow and 0.085 s for SymWide. The training controls do not equalize
inference. Slot 2 required recovery before sealing. Prediction identities
and coverage were checked before supplying labels. A failed file transfer
was repeated under a new filename with the same target SHA-256.
