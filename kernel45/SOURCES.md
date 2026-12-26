# Can a change in training laws remove the transfer gap?

[Generators](scatter.py) · [Paired trials](screen.py) · [All rows](sources.csv)
· [Summary](table.py) · [Previous development](../alias44/DEVELOPMENT.md)

Simulation development only. H43 and H44 are locked and running.
No observations or scores from either evaluation appear here. This
test uses three fresh optimization seeds on 9,536 **reused** development
cases. All readers have the same access to 75 scalar reports, with
eight selected in two stages. Compare 8,192 updates and the last
128-step checkpoint within 48 seconds. Report normalized mean window
RMS in the same order as the earlier study. One is zero change.
Averages are unweighted across the seven columns.

## Paired change

Keep all 124,416 original no-slip and pulse histories. Keep 6 of
18 blocks for each of the seven additional synthetic environments.
In Waves replace the other 12 blocks in each of the three delayed
pulse environments by broader spectral fields or direct arrivals
with a diffuse background. In Transport replace 12 in each of four
transport environments by sheared, dispersive or independently
renewed scalars. Rich makes both replacements. Total training cases
remain 253,440. This changes the *allocation* of a fixed simulation
budget. Improved coverage and loss of examples of other types are
confounded. The study cannot show how a much larger bank would behave.

|8,192 updates|Field|Move|Renew|Rolls|Pulse|Swept|Delay|Mean|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|NoLong|.80466|.82366|1.03904|.52602|.53355|.75374|.60902|.72710|
|NoLong, Waves|.77919|.80907|1.04434|.51760|.54017|.75798|.64354|.72741|
|NoLong, Transport|.80882|.81837|1.02886|.53156|.53669|.77300|.61056|.72969|
|NoLong, Rich|.78218|.80729|1.02813|.52822|.53974|.77521|.64304|.72912|
|DensePolicy|.81439|.82481|1.03820|.53058|.55821|.75743|.61443|.73401|
|DensePolicy, Rich|.79231|.81419|1.02460|.52857|.56349|.77180|.64935|.73490|
|Resolve|.72315|.81926|1.00213|.52686|.54576|.74708|.65269|.71670|
|Resolve, Rich|.71192|.80894|1.00695|.52605|.55023|.76619|.68062|.72156|

|48 seconds|Field|Move|Renew|Rolls|Pulse|Swept|Delay|Mean|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|NoLong|.80523|.82452|1.03688|.52593|.53554|.75413|.60996|.72746|
|NoLong, Waves|.77909|.80877|1.04366|.51716|.54074|.75715|.64397|.72722|
|NoLong, Transport|.80879|.81807|1.02744|.53105|.53766|.77367|.61173|.72977|
|NoLong, Rich|.78288|.80738|1.02740|.52947|.54092|.77475|.64450|.72962|
|DensePolicy|.81345|.82358|1.04066|.52973|.55867|.75617|.61300|.73361|
|DensePolicy, Rich|.79223|.81540|1.02417|.52870|.56116|.77236|.64839|.73463|
|Resolve|.72391|.81947|1.00192|.54310|.57038|.75473|.66927|.72611|
|Resolve, Rich|.71612|.80759|1.00518|.54121|.57455|.76994|.69530|.72998|

## Interpretation

All three readers gain on the new wave probes and lose on delayed
pulses under Rich, at every seed and both budgets. On the latter,
even minimizing separately over the nonnegative ray of each prediction
gives .45480 vs .47898 for NoLong and .44365 vs .46677 for Resolve,
at fixed steps. This calculation requires the answer and measures
lost directional quality. A gain-only correction cannot undo a change
in the ray. It may still improve on the uncorrected model. For the
renewal probes the future pair is exchangeable conditional on the
available past and generator parameters. A signed innovation has a
symmetric conditional law. Its center at zero minimizes expected
spatial RMS by the triangle inequality. All fitted readers exceed one
on that pair. An adaptive policy can have useful effects in one
regime while corrupting a direction elsewhere.

The base data are retained for further development. Resolve's mean
advantage over NoLong shrinks from 1.43% at equal steps to 0.19%
at equal training time. The held trials will use their original rules.

## Reproduction

Run one fit at a time on a single CUDA device using the training and
development folds prepared for H43. No field release is required.
From the repository root with paths `d43` and `d45` set to directories,
run the following. Timing differences affect the short-clock results.

```python
from kernel45 import screen as S, table as T
jobs = [("rich", ["NoLong","DensePolicy"]), ("base", ["DensePolicy","NoLong"]),
        ("waves", ["NoLong"]), ("transport", ["NoLong"])]
d45.mkdir(exist_ok=True)
for i,seed in enumerate(S.SEEDS):
    step = -1 if i==1 else 1
    for mode,names in jobs[::step]:
        S.one(d43,d45,names[::step],mode,seed)
for i,seed in enumerate(S.SEEDS):
    for mode in (["base","rich"] if i!=1 else ["rich","base"]):
        S.one(d43,d45,["Resolve"],mode,seed)
T.report(d45,T.BASIC+[("Resolve",m) for m in ("base","rich")])
```
