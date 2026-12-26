# Development evidence for the H44 candidate

[Decision](DECISION.md) · [Earlier tests](SHIFT.md) · [Window generators](trials.py)
· [All development rows](potential.csv) · [Reproduction](pilot.py)

The following results are model selection on simulations. They are
not independent confirmation. Use three seeds, 8,192 steps or 48 s,
on a laptop GPU. Each of 13 original source development blocks
contains 576 examples. Eight new development probes have 256 each.
There are 9,536 histories. For a given fit, recompute counterfactual
errors under each of the four address sets to evaluate policies.
All configurations share weights at the same seed and checkpoint.

The new wave probes separate a direct arrival and eight reflections
from a 68-component diffuse sum, each at two spatial bands. The
other four probes form pairs of smoothly translated fields and
independently renewed snapshots with the same point transform.
Use the same settings as H43 for the original blocks. Each score
divides summed spatial error norms by summed zero-change errors.
Average ratios within each family, then average the seven families.
One is zero change. Smaller is better.

|8,192 steps|New waves|Moving|Renewed|Rolls|Pulses|Swept|Delayed|Mean|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Raw|.8038|.8218|1.0440|.5174|.5335|.7835|.5950|.7284|
|Likelihood|.8094|.8263|1.0013|.5174|.5352|.7833|.6088|.7260|
|Censor|.7235|.8137|1.0005|.5200|.5672|.7698|.6951|.7271|
|Selected|.7180|.8221|1.0023|.5199|.5466|.7700|.6453|.7177|

|48 seconds|New waves|Moving|Renewed|Rolls|Pulses|Swept|Delayed|Mean|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Raw|.8098|.8226|1.0330|.5350|.5567|.7896|.6115|.7369|
|Likelihood|.8152|.8252|1.0006|.5350|.5587|.7901|.6260|.7358|
|Censor|.7257|.8132|1.0004|.5387|.5910|.7779|.7058|.7361|
|Selected|.7203|.8212|1.0016|.5385|.5724|.7770|.6610|.7274|

The pilot calls Selected **NoCensor** and Censor **Learned**.
They switch names for the frozen evaluation, where the selected
method is always Resolve.Learned. Pilot variants NegPhase, NoWave
and NoFlow modify the censored pilot. The formal interventions
instead modify the selected estimator. Computation of the
counterfactual second action in the pilot uses only its own first
reports. The formal reader additionally enforces this in the serving
interface and measures the separate inference time of each action.

The fixed-step new-wave result comes mostly from long arrivals
(.5672 → .4572) and long diffuse waves (.8011 → .6090). The
short diffuse result (.9983) is barely informative. The pilot
with reversed wave response has new-wave risk 1.0452. Sparse
pulses and delayed fields remain a weakness of the dense wave
prior. Convection rolls lose slightly even though translated fields
can benefit. The second censor removes too much useful signal
in delayed fields. It comes close to one under independent renewal
but cannot be declared better than zero.

The full observation correction with coefficient .35 reduces
the seven-family mean versus a zero coefficient by about .0006.
The difference is favorable in all three seeds at both budgets
in this development comparison. In the fixed-step comparison
the correction changes the first move in .89% of examples and
only the second in 4.01%. Removing the between-model covariance
reduces that frequency and offers little gain. These are small
effects from a selected configuration. The largest observed
difference in the new waves is in the decoder.

## Intermediate controls

[Carrier](carrier.csv) tested direct harmonic transport, phase
misalignment and an empty branch. [Order](chron.csv) and
[ranks](ranks.csv) test all permutations of four ordered
snapshots on eight common sites. Under conditional exchangeability
of the four frames and a fixed score, at most two of 24 positions
can have conservative rank at most two. This is an unconditional
bound over a random ordering. It does not prove that the center
can be reconstructed. Enforcing it as a hard test hurt ordered
simulations. [Probe](probe.csv), [exterior skill](innovation.csv),
[alternate references](learned.csv) and [forecast scores](predict.csv)
test time-zero forecasting against sign-symmetric change, local and
global historical means. The central target does not enter these
exterior tests. Excellent exterior fit alone did not ensure good
interior reconstruction.

Run `python -m alias44.pilot H43 WORK SEED` for each of 43537, 43541
and 43543 separately, then repeat with no SEED to write the CSV.
H43 must contain the source training and validation files. GPU
timing can change the selected checkpoint in the 48 s arm.
