# Training commitment for exterior-only transfer

This is the blind **training** contract. It determines all 704
optimization trajectories and both checkpoints before any member
of the new reserve is evaluated. The independent decision contract
will name one primary approach, its controls, any source calibration
and the statistical test before any reserve forecast. We can examine
previously exposed development and historical studies. No use of
the new external or simulation tests is permitted to select a setup.
All 44 entries will be reported. The simulation bank, including its
generating equations, is part of the training prior. A reader receives
no system ID, hidden state, physics parameters, elapsed time, hidden
sensor value or companion record at inference.

**Schedule.** [Trial](trial.py) is the exact list, order and seed
assignment. Use the Twelve and Thermal1Now layouts with eight new
paired seeds per candidate. Every seed is repeated for all 44 arms
and both layouts. Circulate the order across devices. Each card runs
one training task at a time after the preceding development worker
releases the device lock. One 300-second cap per layout and seed per
arm gives a nominal 58.67 GPU hours if all optimizers reached 32,768
steps in time. The fixed-update comparisons can require additional
work. This is a training cap, not a claim of equal inference latency.
Report actual inference times and separate costs for calibration and
non-neural estimators. Historical screening costs are separate. No
budget comparison with a previous trial or a smaller reference set.

**Parity.** Use all study files [in the training partition](packed.py).
These are file indices 0–223 and 256–1439 on all eight simulation
shards for each family. The 224–227 development files, 1440–1463
calibration files and 1464–1535 confirmation files are excluded from
these fits. No records 228–255 are used here. Read the same 75
positions and the same supervised 160-component strip per example.
Each step draws 128 full quartets per family. Cases have no access
to other measurements in a batch. A loss may use all four targets,
contrasts and measurements of its training quartet. Candidate models
have access to the same labels. Ablations can ignore some and some
baselines omit privileged training structure.

**Measurement.** [Meter](meter.py) uses one CUDA stream with a
captured replay of sampling by fixed indices, loss, gradient,
clipping and AdamW. Paired seeds use a separate common RNG for those
indices. Check its digest, step counter, terminal loss and checkpoint
finiteness. No dropout or stochastic replay operations. No quality
measure picks a checkpoint. TF32 is permitted for all. Include
model-dependent preprocessing, model initialization, per-arm index
generation, optimizer setup, graph capture, updates and previous
snapshot overhead in synchronized wall time. Common file loading,
package import, telemetry outside the model, post-hoc verification,
serialization and scoring are separate. Retain the last completed
512-step checkpoint at or below 300 seconds and exactly step 32,768
on the **same** optimization path, whichever comes first. Later steps
cannot be used for the timed checkpoint. No operation padding of the
direct, projected or mirror comparison. The decision contract will
require reporting the two budgets separately.

**Controls.** [Sparse, local and direct baselines](COMPARATORS.md),
[oriented](ORBIT.md) and [unoriented](EVOLUTION.md) readers,
[conditional displacements](SECANT.md), [measured differences](RATES.md)
and [the two-path hypothesis](RESPONSE.md) share the common API.
The launch bundle manifest commits exact source bytes. A restart
may reuse only matching model, seed, trial, layout, source and weight
digests. A missing case retains its assignment. Record any necessary
departure from the program before evaluation. No rerandomization after
a numerical failure. The local checks cover all 88 model/layout pairs.
A CPU clock replay with the four structurally distinct readers passed
after increasing the **CPU test** limit from 1.65 to 5.25 seconds to
make room for its initial optimizer setup. The A800 limit was unchanged.
