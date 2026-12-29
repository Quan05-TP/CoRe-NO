# H53 | Exterior measurements and interior spatial changes

[中文结果与研究边界](H53_ZH.md)

**[Seven-panel results](TRANSPORT_RESULTS.md)** show a 5–6% reduction in distant spatial error against AKR and Trace, second of 74 by shared-model mean, and a failed specialist and acquisition test. The [wave controls](WAVE_SUPPORT.md) isolate ambiguity, missed purchases and failures to decode useful readings. [All tables](report/gradient/) · [Protocol](TRANSPORT.md) · [Run](TRANSPORT_RUN.md).

[What the observations identify](IDENTIFIABILITY.md) explains the two-world bound, what a better candidate could recover and how to separate targeted acquisition from simply changing how often each action is chosen.

**[Frozen transfer](TRANSFER_RESULTS.md)** on four public PDEGym archives shows a reliable gain over AKR but losses to the best shared reader and the panel-wise envelope. [Seven-panel replication](TRANSPORT.md) · [Staged runners](TRANSPORT_RUN.md).

**[Origin results](ORIGIN_RESULTS.md)** show second place of 66 on the three-system average, little public spatial skill, and no reliable purchase benefit. [Study](ORIGIN.md) · [Theory and implementation](ORIGIN_METHOD.md) · [Commands](ORIGIN_RUN.md) · [Three-cohort fixed sampling check](REPEAT.md) · [Frozen PDEGym transfer design](TRANSFER.md).

**[Path follow-up](PATH_RESULTS.md)** tests a learned spatial median and a pilot acquisition policy on 313 further records. [Data](PATH.md) · [Method](PATH_METHOD.md) · [Diagnostics](PATH_AUDIT.md) · [Run](PATH_RUN.md).

**[Census results](CENSUS_RESULTS.md)** show first place on the registered shared-reader average at gap 14, an effective tie with Coupled, six losses to panel specialists and a failed acquisition test. The full gate failed.

**Census** adds a separate cohort checked against the expanded history, six panels, two training clocks, and a conditional estimate of recoverable spatial components. [Protocol](CENSUS.md) · [Method](CENSUS_METHOD.md) · [Reproduction](CENSUS_RUN.md) · [Error decomposition](CENSUS_AUDIT.md) · [Supplementary controls](CENSUS_CONTROLS.md).

**[Acoustic trajectory audit](LINEAGE.md).** Frontier and several extensions reused earlier acoustic episodes. These results are retrospective. No new-holdout claim applies to those comparisons.

**[Primary results and limitations](RESULTS.md).** RelayPlain beat
the 12 application controls at both training budgets. The full 47-rival
test failed, as did the older-record and [joint](JOINT_RESULTS.md) acquisition tests. The tables retain
all primary comparators, without selecting a favorable reporting pool.

[Distance and decision results](APERTURE_RESULTS.md) · [Frontier results](FRONTIER_RESULTS.md) ·
[Spatial tests and acquisition](MEDIUM.md) · [Directional risk](POLAR.md) ·
[Disjoint calibration](DISJOINT.md) · [Original cohort plan](FRONTIER_TEST.md) · [Reproduce Frontier](FRONTIER_RUN.md) ·
[Station outages](CUT_RUN.md) · [Run and reproduce](RUN.md) ·
[Protocol](RESERVE.md) · [Scoring](READOUT.md) · [Methods](METHODS.md) ·
[Development evidence](DEVELOPMENT.md) · [Acquisition supplement](AUXILIARY.md).

[H52](../parity52/RESULTS.md)
is development evidence. See the [geometry](geometry.py) and [observation
interface](purchase.py). Run `python -m unittest reach53.test_geometry` from the
repository root. Public inputs to a reconstruction are purchased scalar values,
a validity mask, relative grid coordinates and sample times. The model receives
no equation, source name, trajectory identifier, interior anchor or material map.

* The primary contrast is the signed last native increment on a central
  4 by 4 square. Subtract the patch mean to score spatial structure, and
  keep the full increment as a co-constraint. Separate simultaneous measurement
  from forecasts with last exterior time one and two native ticks earlier.
* Hold the center and pitch fixed. Move the inner row on each side to gaps
  4, 8 and 14 target pitches. The back row stays 16 pitches from the target.
  Change lateral spacing and time step separately. Evaluate a staggered layout
  absent from the training set, missing sites, noise, and 15 by 5 histories.
  A separate configuration exactly recovers the H50 Cross layout.
* For a retrospective decision read 23 sites at three times, choose two of
  ten eligible additional sites together, then obtain their three values.
  There are 45 actions. Action zero produces the original 25-site observation.
  Never expose alternative outcomes to the policy. This is an archived-sensor
  query, not a claim about placing real-time sensors retrospectively.
* A prediction of low loss indicates expected recovery under a distribution.
  An exact equivalence class in a controlled experiment can establish
  non-uniqueness under specified assumptions. Report these separately.
