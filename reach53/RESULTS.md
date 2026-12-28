# What the H53 experiments support

**The registered cross-system superiority test failed.** On 12,672 windows
the chosen reader RelayPlain beat every member of the 12-method application
set in every panel under both budgets. Against the full comparison it was
first only on thermal temperature at equal time, and on no panel at equal
updates. The favorable comparison needs both the name and the size of its
control set.

## Estimand and interpretation

From 75 exterior scalar measurements, predict 16 **signed changes** over
the last native time step on a central 4 by 4 patch. Take the RMS of the
error after subtracting its spatial mean, sum over windows and layouts,
and normalize by the same sum for predicting zero. Lower is better.
This measures spatial structure in the increment. It does not recover the
absolute state. Report the corresponding uncentered error separately.
Pressure gets one fifth of total weight split between the first two
panels. Four other families receive one fifth each. Eight seeds, two
checkpoints on the same optimization paths. The 832 held records have 307
resampling units, counting pressure trajectories separately, grouping
Euler rows across gases, smoke by forcing and the thermal layer by
coefficient pair. All six are custom tests. See the [protocol](RESERVE.md),
[construction](READOUT.md) and [prediction commitments](PREDICTIONS.md).

## Full results at equal observation count

Ranks are among 48 readers. The last two columns report relative error
reduction against the best member of the smaller application set.
GatedOdd led that set on all six main panels. The full panel comparator
always excludes RelayPlain, even where it loses.

|Panel|135 s, rank|Best other|16,384 updates, rank|Best other|Application, time|Application, updates|
|---|---:|---|---:|---|---:|---:|
|Inclusions|0.85219, 4|NoProduct 0.85111|0.86707, 15|Flow 0.86301|+2.57%|+2.48%|
|Interfaces|0.80041, 3|RelayEnergy 0.79872|0.82479, 14|NoShrink 0.81844|+4.14%|+3.92%|
|Buoyant smoke|0.98844, 4|FreeGain 0.98787|0.99038, 10|NoShrink 0.98987|+0.32%|+0.28%|
|Thermal layer|0.70006, 1|NoProduct 0.70117|0.72394, 11|RelayWide 0.71707|+6.16%|+5.01%|
|Euler|0.96668, 7|NoProduct 0.96558|0.97293, 16|Flow 0.97108|+1.06%|+0.76%|
|Planetary height|0.83089, 7|FreeGain 0.82952|0.83284, 5|FreeGain 0.83131|+0.76%|+0.75%|
|Family mean|0.86247, 2|NoProduct 0.86227|0.87321, 11|RelayWide 0.87097|+2.14%|+1.86%|

The last row ranks **one reader used everywhere**. The envelope below
chooses the best competitor separately on each panel. This tougher
benchmark is a performance target, not a deployable algorithm. The
two-sided intervals use 10,000 paired hierarchical resamples with
reselection. Positive numbers favor RelayPlain.

|Competitors|Time gain % [95% interval]|Seed wins|Update gain % [95% interval]|Seed wins|
|---|---:|---:|---:|---:|
|Application set, 12|+2.143 [1.954, 2.324]|8/8|+1.856 [1.677, 2.016]|8/8|
|Application plus six close readers|−0.037 [−0.145, 0.047]|1/8|−0.178 [−0.302, −0.109]|0/8|
|Best shared rival|−0.024 [−0.131, 0.054]|1/8|−0.257 [−0.371, −0.153]|0/8|
|All 47 per panel|−0.077 [−0.216, −0.033]|0/8|−0.367 [−0.496, −0.277]|0/8|

The uncentered mean errors were 0.72348 and 0.73397. Against the full
uncentered envelope the increases were 0.164% and 0.499%. The one-percent
tolerance alone cannot satisfy the [decision rule](report/verdict.json).
The hierarchy stopped at its first comparison. Interpret the following
diagnostics descriptively.

## Mechanisms and failure analysis

* At gap 14 the centered mean error reached 0.95034 and 0.95442. The gaps
  to the best-per-panel envelope were 0.119% and 0.274%. At equal time
  pooled signed spatial cosines were 0.199 and 0.240 in pressure, 0.028
  for smoke, 0.323 in the thermal layer, 0.084 for Euler and 0.378 on the
  planetary grid. Even the best post hoc scalar multiplying *all* predicted
  pressure responses in each panel reduces the residual by less than
  0.004 percentage points of target squared energy. These are squared
  norm diagnostics. A low correlation does not prove impossibility.
  [Time modes](report/time/modes.csv) · [Pitch](report/time/pitch.csv)
* Removing five entire station traces produced 0.96562 against Senseiver
  at 0.89909 at equal time. At fixed updates the corresponding numbers
  were 0.96300 and 0.91187. [Outage protocol](CUT_TEST.md) tests whether
  the training distribution and artificially large edge differences can
  explain this result. Its findings cannot change this ranking.
* Resolve lost to FreeGain by 0.702% and 1.025% in spatial risk. A rule
  predicting success more often on easy cases does not establish that
  suppressing a component reduces error. Inspect [reliability](report/time/reliability.csv)
  and [selective risk](report/time/selective.csv) under transfer.
* The 69 + 6 purchase policy Paired lost to the best rival by 0.179%
  and 0.099% in spatial risk with RelayPlain as both selector's reader
  and reconstructor. The source-optimal constant already beats it.
  Per-window hindsight receives privileged information and is excluded.
* In a separate [50 + 25 historical observation test](SPAN_TEST.md), the
  Value selector lost at gap 14 on unseen pressure to Delay3 at equal
  time, 0.87849 versus 0.87613, and to OnlyClock at equal updates,
  0.89675 versus 0.89449. It won one paired seed in eight at each clock.
  It won only two of eight at each clock on smoke, where all relative
  mixed losses were near one for the leading methods. The [decision](report/span/decision.json)
  failed. This test uses a mixture of two norms, distinct from the main
  centered metric.

## Cost and evidence

The 872 main and supplementary fits comprise 264 tuning runs, 352 reader
fits and 256 policies, totaling 20.48 A800 device-hours in the fit timers.
Source creation, evaluation and the separate historical experiments are
outside this number. The median RelayPlain run reached 62,752 updates
inside 135 seconds. The update-matched checkpoint took 35.57 seconds.
The median measured per-row GPU times on batched time-checkpoint inference
were 6.68 microseconds for RelayPlain and 4.73 for Lift. These measures
do not establish equal latency or equal FLOPs.

* [Rankings](report/ranking.csv) and [paired effects](report/primary.csv)
  include unfavorable results. [Additional controls](report/supplement.csv)
  show the separate estimation and acquisition experiments.
* [Time risks](report/time/risks.csv), [fixed risks](report/fixed/risks.csv)
  and the two cell tables give data without reweighting favorable cases.
* [Fit ledger](report/costs/fits.csv), [latency](report/costs/speed.csv),
  [manifest](report/record.json) and [exporter](release.py) bind tables to
  sealed predictions. Public extracts contain no raw fields or parameters.
  [Run guide](RUN.md) describes the complete procedure.
