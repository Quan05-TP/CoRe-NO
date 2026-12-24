# Timing and integrity of the colliding thermals

All 23 files have 45 selected frames each, including three separate
windows per run. The initial compressed exterior readings were distinct
in all 23 files. The [planned](COLLISION.md) stride of 20 records is
**nominally** 10 seconds. The first range read spanned a field and
the following timestamp. We therefore read the timestamp of each
selected record separately as well. The same times occur across all
23 trajectories. Actual within-window spacings range from 9.895833
to 10.026042 seconds. Maximum departure of an individual timestamp
from its nominal value was 0.130209 seconds (rounded up).

Run `python -m continuum25.clock ROOT 3` after the data builder
to reproduce [the time checks](collision_times.json) against
[the original receipts](collision.json). The specified indices
remain unchanged. No interpolation or extra input channel was
introduced. These are fixed-index increments, not time derivatives.
Reference labels remain separate. This release publishes receipts,
not fields. Data and normalization are credited in [the plan](COLLISION.md).
