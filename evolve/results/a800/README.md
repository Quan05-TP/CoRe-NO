# Evolve replication on A800 hardware

Eight worker logs account for 240 distinct neural fits. The 336 A800 device
records include two additional evaluation variants of Wave. In each regime,
23 methods on three held-out systems and eight seed slots yield 552 forecasts.
Deterministic predictions share seed slots. The logs identify the GPU model
and the slots but contain no globally unique hardware identifiers.

The primary error is the mean of per-trajectory RMSEs over two future frames.
The macro result averages three error ratios with equal weight. Positive gains
favor the named method against the strongest external control on each system.

| Regime | Wave | Modes | Shrink |
| --- | ---: | ---: | ---: |
| 512 updates | −8.478% | +5.082% | +6.385% |
| Four seconds of accepted training updates | −12.077% | +5.082% | +6.385% |

The fixed-step gains agree with the local run to three decimals. Under the
time cap, Wave completed 1,744 updates per fit and lost 12.077% against the
external envelope, compared with 9.618% locally. Training time excludes
validation and setup. The regimes do not match neural and analytical FLOPs.
Shrink's gains were 16.601% on CFD, 0.555% on Acoustic and 2.000% on RB.
Only CFD passed the stability rule. RB's upper interval endpoint reached
1.0011 when resampling whole parameter settings. Against all controls,
Shrink had 0.049% higher macro error. Modes and Shrink are exploratory.

The tables report pointwise 95% intervals from 10,000 paired draws with
control reselection. The intervals condition on these systems and fits.
This replication uses the same held-out trajectories as the local analysis.

Run `python -m evolve.recheck ARCHIVE_DIRECTORY` from `research423` with
both original ZIP files. The script validates inventories, receipt links,
report hashes, ratios, stability flags and published bytes. The Evolve
archive contains forecast and score hashes only. It cannot support an
independent reconstruction of per-trajectory errors or bootstrap draws.
