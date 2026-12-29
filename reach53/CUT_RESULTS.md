# Restoring a thinned measurement array

**The missing-station failure is partly repairable. The proposed rule for
choosing a correlation length did not win.** The [frozen comparison](CUT_TEST.md)
used 20 stations at three times, 12 simultaneous layouts, and eight paired
seeds. The four primary panels have 460 records, 9,436 windows and 159
resampling units. The public thermal supplement has 70 records but only
eight distinct initial fields. It carries no primary weight.

[All scores](report/cut/scores.csv) · [Paired comparisons](report/cut/contrasts.csv)
· [Decision](report/cut/decision.json) · [Costs](report/cut/costs.csv)
· [Signed ledger](PREDICTIONS.md) · [Reproduction](CUT_RUN.md)

## What changed

Under five randomly missing traces, the original clean-trained RelayPlain
had a centered risk of 0.96256 at equal time. Changing to paired masked
training and masked validation reduced it to 0.89304, a 7.22% improvement.
The corresponding fixed-update improvement was 5.91%. NoProduct improved
by 7.49% and 6.05%. These are replays of previously trained readers against
the new inputs. They include the effect of changing the validation masks.

Stencil adds edgewise kriging to NoProduct, preserving the validity bits.
The following gains compare that combined reader with re-trained controls
or analytical estimators. Positive percentages favor Stencil. The last
line is the registered test. Intervals resample paired seeds and physical
units 10,000 times and reselect the best alternative within each panel.

|Random outages, reference|135 s, gain % [95% interval]|16,384 updates, gain % [95% interval]|
|---|---:|---:|
|AKR|6.394 [5.906, 6.932]|5.433 [4.998, 5.907]|
|Senseiver|3.439 [3.054, 3.857]|4.275 [3.886, 4.678]|
|NoProduct|1.039 [0.888, 1.194]|1.648 [1.467, 1.841]|
|Best of the 26 controls outside the six completion variants|1.005 [0.813, 1.126]|1.151 [0.983, 1.302]|
|Inverse distance|0.259 [0.167, 0.349]|0.240 [0.182, 0.302]|
|Equal length weights|0.219 [0.106, 0.331]|0.165 [0.106, 0.228]|
|Fixed length 4.5|−0.042 [−0.123, 0.041]|−0.018 [−0.083, 0.051]|
|Best of all 31 alternatives|−0.067 [−0.156, −0.012]|−0.027 [−0.100, 0.016]|

Against the 26 non-completion methods the four gains were 1.25%, 2.63%,
0.08%, 0.47% at equal time and 1.65%, 3.02%, 0.07%, 0.33% at equal
updates, ordered by acoustic waves, thermal rolls, smoke and gas.
Only the smoke interval included zero under each budget. These comparisons
are descriptive. The six completion variants took the first six positions
by the four-panel mean under both budgets. SameLength led both at 0.88204
and 0.89131. Stencil was third and second at 0.88241 and 0.89147. Against
panel-specific winners it won only two seeds each time and no single
panel under both budgets. The nominal test failed.

## Limits

At gap 14 the excess risk versus all rivals was 0.113% and 0.042%.
Removing five stations on one side instead of at random reversed the
comparison with the 26 non-completion controls. The excess risks were
0.625% and 1.028%. A single remaining local sensor is insufficient to
estimate within-edge gradients. A filled trace carries no new independent
evidence. This experiment supports the importance of exposing the model
to realistic outages and the value of some forms of local completion
under scattered loss. It cannot attribute the benefit to selecting
weights from the measurements or generalize it to large contiguous gaps.

Mean equal-time batched inference costs in microseconds per window were
4.83 for NoProduct, 5.15 for SameLength, 5.88 for Stencil and 7.24 for
Senseiver. Training cost and observation counts are controlled on each
clock. Inference costs are measured separately.
