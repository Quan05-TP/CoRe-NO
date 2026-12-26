# Trade a temporal stencil for spatial coverage?

[Earlier pilot](PILOTS.md) · [Catalog and control](arrangement.py) · [Scores](screens.csv)
· [Reproduction](screens.py) · [Prospective cases](RESERVE.md)

These are local development experiments on the same 3,456 simulated
windows many times. No withheld flow, measured acoustic or role 2
readings entered development. Values are mean spatial RMS divided by
zero-change risk per panel, averaged over the three panels in each
family. Lower is better. We add a second 62,208-case training fold
with independent seeds and retain the same validation. No hidden
control or system labels are inputs.

## Why extra computation can mimic a useful measurement

A first [conditional covariance reader](response.py) came to .71770
on convection and .71091 on pulses. Its prefix alone scored .71759
and .71254. Fitting the innovation mechanism on a disjoint simulation
fold after freezing the [encoder](feedback.py) gave .71900 and .70974.
An earlier attempt allowed the gradient to spoil the first prediction
to increase its apparent improvement. We detached the comparison
arm. We do not interpret confidence heads from these pilots.

The first [grouped policy](blocks.py) seemed to reduce errors from
.67179 and .67548 to .66675 and .65177. Replacing each extra reading
with a known past or nearby value gave **.66683 and .65176** with
the same weights. The two extra decoder passes themselves explain
most of the apparent gains. The [zero-innovation version](innovation.py)
leaves the predicted field and latent states exactly unchanged at
the reference value. Its final scores were .66395 and .66546, slightly
worse than choosing both groups before seeing any new values
(.66377 and .66473). The [order-based prefix](prolong.py) improved
the decoder but a learned post-hoc update still had little effect.
These passes used a one-cycle schedule, with 5,120 steps for the
grouped versions. Compare them only within their own runs.

## Equal clock and equal steps

With AdamW and a moving parameter average we used a common index stream
and charged each reader for preparation, compilation and training.
Local RTX 4060 wall times include cold-start overhead for the first
fit, which can be substantial at 24 seconds. No timed claim follows
from a single ordering. The short experiments use a 24-second cap
and a 5,120-step arm, batch 128 and learning rate .00065. The long
check uses 67 seconds, 16,384 updates and .00054, so it also changes
the learning rate. The [table](screens.csv) includes repetitions of
the same fixed-step trajectories. Do not count them as new seeds.

|Pilot, seed 43537|Heat at 24 s|Pulses at 24 s|Heat at 5,120|Pulses at 5,120|
|---|---:|---:|---:|---:|
|Prolong, sequential|.60172|.64654|.57750|.57845|
|Prolong, prefix only|.60176|.64908|.57729|.57999|
|OrderDense, fixed sites|.56893|.53609|.56892|.53639|
|Cone, fixed sites|.58571|.52078|.58465|.52241|

These rows use the clockP43 ordering. The clockA43 trial includes
March, Regress, Conv, Fourier, DeepONet and Attention as implemented
in this project. The neural controls supervise only the center
increment here. Classical fixed-site controls on the same validation
gave 1.07609 and .96335 for FullAKR, 1.04714 and 1.64333 for Trace,
and 1.01041 and .99187 for TraceJ0. They have different fit costs.

## A contrast that persists after retraining

At0 restores all eight reports which have time histories. At9 spends
the same eight readings at new sites next to the four short traces.
Use a time extrapolation for the missing original readings and expose
the spatial differences on three scales, treated as signed features.
At9Masked removes those extra differences at inference. At9Null
repeats training from the same initialization with differences zero.
The latter still spends the eight measurements in our accounting.
This design was selected after a sweep of ten fixed layouts. Its
specialist has 2,552,192 parameters versus At0's 2,521,472.

|Average over 43537, 43541, 43543|Heat at 24 s|Pulses at 24 s|Heat at 5,120|Pulses at 5,120|
|---|---:|---:|---:|---:|
|At0|.57775|.52783|.57576|.53090|
|At9|.56298|.57889|.56049|.58187|
|At9Masked|.60510|.60756|.60131|.61019|
|At9Null|.57847|.57642|.57308|.58034|

At9 beats At0 on convection and loses on waves at both endpoints
in all three seeds. At fixed steps the improvements are +2.65% and
−9.60%, respectively. Compared with independent retraining after
ablation the differences are +2.20% and −0.26%. Test-time masking
alone would suggest +6.79% and +4.64%. The two sensor actions carry
different information. The study does not yet establish that choosing
between them is useful beyond the best single layout.

Run the preparation functions in [laboratory](laboratory.py) and
[waves](waves.py) for roles 0 and 1 under `base / "physics"`, then
for role 0 under `base / "feedback"` inside `with feedback.fresh()`.
Run `python -m design43.audit_reader` for the implementation checks.
For the table, capture stdout of `screens.run(base, name)` in
`name + ".log"` for each entry of `screens.TRIALS`, then call
`screens.table(folder, target)`. The masked-site diagnostic was
added in swapB43 after swapA43 and is absent in the earlier output.
