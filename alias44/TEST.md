# What a reconstruction must demonstrate in the reserved systems

[Four rooms](RESERVE.md) · [Two planes from the same runs](POROUS.md)
· [H43](../design43/DECISION.md) · [Phase check](BRANCHES.md)

This specifies the held cohorts and comparisons. Models are still
under development on synthetic data. H41 is scoring and H42 is
archiving. Neither new held input nor its endpoint has been shown
to any forecasting procedure.

Use all 12,288 windows. Treat each room and each complete porous
run as one cluster. Retain both planes from the same run in the
same bootstrap draw. All eight training seeds apply to all windows.
The physical system, grouping variables, signal amplitude, clock
stride, filter and any other window in the test collection are
unavailable to the model. The first 67 readings and two groups
of four are defined in [designs.py](../design43/designs.py).
A trial has a fixed budget of 75 exterior scalars. The output is
the signed 16-vector of changes from the first to the second
unobserved time. No measured location is inside the 10 by 10 hole.

Use the mean spatial RMS of the error divided by that of zero
change over each panel. Pool windows before taking a ratio. Average
the two porous ratios equally. Weight sound and porous convection
equally in the combined result. Give the full per-panel breakdown
and the performance in each room, filter, stride, early and late
period, plane, run and porous width. Do not treat the planes,
strides, sources or positions as independent physical systems.
With four rooms and twelve run settings, even a positive interval
can reflect a narrow range of geometries or conditions.

Use one frozen reader across both systems and both budgets. Retain
all original H43 models at the two checkpoints per seed, using
exactly their existing weights. Use the same 253,440 source rows,
seed-specific samples, optimizer and training limits for new fits.
Include all H43 trained and static entries in the practical
comparison. Also compare with each listed fixed and adaptive method,
the exact same queries replayed by other decoders and a full envelope
including interventions. Publish the frequency and cost of switching
programs, calibration, retained risk, inference times and
unattainable four-program minimum separately.

Use 10,000 joint bootstrap repetitions with paired seed resampling,
reselecting the envelope in each draw. A stable win needs lower
pointwise 95% limit above zero and 8/8 positive paired seed gains at
both budgets. Require both physical families, both planes and the
combined result to beat the strongest practical comparator. Require
the same result against the replay pool to attribute the advantage
to the decoder. Show the best common comparator and the best one
per panel. A zero signal or an undefined comparison cannot count as
a win. If a static zero forecast wins, that fact is part of the
scientific result.

Freeze the model list, nominee and code before feeding in any
measurements. Commit one combined footprint of predictions before
opening the central responses. Publish unfavorable outcomes and
retain every original reservation.
