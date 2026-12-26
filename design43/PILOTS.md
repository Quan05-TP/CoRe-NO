# Development only

[Mechanism](MECHANISM.md) · [Validation](validation.csv) · [Script](development.py)

Train a library of 32 components on 31,104 synthetic waves and
31,104 no-slip simulator windows from 288 trajectories. No trajectory
or pulse is shared with the 3,456 validation windows. Panels 0–2 use
96 different initial states in total. Each state occurs in two phases
and nine width/clock combinations. Panels 3–5 contain 576 independent
pulses each, with two, six and fourteen interfering paths. Different
parameters within one simulator do not constitute independent systems.

For k = 6, temperature 4 and rate .65, the Full policy improves the
pooled root mean square over Original by 1.68% in convection and
1.44% in waves. But the comparison **changes sign** for convection
when using average per-window spatial RMS followed by equal weighting
of the three Hold-normalized panels. Convection scores .91608 vs
.90945 for Original and .90575 for Between. Wave scores are .93652
vs .9502 for Original and .93899 for Prior. Smaller is better.
The hardest convection stratum scores 1.05234, so the predicted
change is worse than holding still. Aggregate gains over the fixed
instrument do not establish superiority to adaptive alternatives.

After an initial ten-setting sweep of pooled RMS we evaluated six
settings with the per-window metric and the controls in the CSV.
The Full policy has the lowest wave mean within each setting.
Its heat mean wins within only one of the six, where the difference
is tiny (.91099 vs .91168). The comparison includes repeated
adaptation to validation. There is no held result in this table.

Reproduce with the two `prepare` functions in laboratory.py and
waves.py for roles 0 and 1. Load the training data with
`data, _ = waves.load(base, 0)`, then run
`development.screen(base, transport.train(data), new_csv)`.
These calculations are separate from the fixed instruments and
predeclared estimators of H38, H41 and H42. The pilot uses a
common bank and decoder. It does not establish that the reader
is competitive with a strong independently trained estimator.
