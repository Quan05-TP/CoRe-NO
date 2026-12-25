# More updates can amplify the wrong signal

The [first screen](pilot/scores.csv) used one seed, a 36 s cap, and
8,192 steps. In that screen the geometric Joint head underperformed an
unrestricted Direct head on six of seven released panels at fixed
updates (the exception was Periodic). Relative phase agreement at depth
five improved over dropping the phase loss from .389/.393 to .422/.427
on Layer and Gauss. Direct reached .486/.446 and LiftNative reached
.505/.496. The comparison supports keeping a phase diagnostic. It gives
no reason by itself to impose the exact exterior continuation in
[the rank calculation](../OBSERVABLE.md). See [phase](pilot/phase.csv)
and [training clocks](pilot/clocks.csv).

## Within-trajectory comparison

Retain Regress, Direct, Native, H31SymWide, Joint, H31LiftNative,
Transport33 and H31March. Same single seed 344047, 32 blocks per stream
per update, 384 member examples, AdamW with LR .00041 and moving
averages, summed over three input streams on a single RTX 4060 Laptop.
Every method uses the same bank of 118,784, 49,152 and 79,872 blocks.
Exterior observations are identical for every reader. All fits here
are exploratory, with prior development on these released H29 panels.
The aggregate reports the average of method skills. Neither eight
replicates nor an ensemble forecast is intended. Grouped loss terms in
legacy training can involve independent pressure rows within a block.
The new losses treat each row separately.

Use EMA snapshots after 8,192, 16,384 and 24,576 updates **on a
single training trajectory** per reader. A second budget of 108 seconds
includes the preprocessing and updates within training. The index
sampler lays out one stream at a time. Changing the maximum number of
steps can change the prefix at the same seed. The short independent
screen should therefore not be subtracted from the endpoint of this
experiment. Check identities inside each cohort via the draw digest,
and see [clock receipts](series/clocks.csv), [scores](series/scores.csv),
and [phase diagnostics](series/phase.csv).

Skill is 100 times one minus mean spatial RMSE divided by mean RMSE
of zero change. Larger is better. Last column counts positive changes
from the first to the last step checkpoint.

|Historical panel|8,192|16,384|24,576|108 s|Improved|
|---|---:|---:|---:|---:|---:|
|Wave-Layer|23.21|24.50|25.06|24.48|8/8|
|Wave-Gauss|22.09|23.88|24.43|23.57|8/8|
|Periodic|12.93|12.54|12.35|12.46|3/8|
|DevitoIn|50.30|53.09|53.62|52.99|8/8|
|DevitoOut|53.77|56.89|57.57|56.92|8/8|
|Roll H|−1.44|−2.09|−3.04|−2.27|0/8|
|Roll V|10.40|9.12|6.91|8.57|1/8|

At depth five the complex-mode amplitude ratio on the horizontal
thermal views grows from .119 to .165. Signed lag quadrature moves
from −.018 to .006 and relative phase agreement from −.003 to .008.
For the vertical views amplitude grows from .336 to .403 and relative
agreement drops from .427 to .421. On the two pressure sets the
corresponding relative agreement grows from .474/.452 to .517/.496.
Larger forecasts without more directional information can explain part
of the thermal loss. These comparisons cannot separate finite simulation
diversity, mismatch of physical priors, missing velocities and other
effects. [Nonlinear challenges](../../resolve31/development/PAIR_RESULTS.md)
show why the general ambiguity problem requires more than optimization.
There is no claim that the additional steps hurt every training law.
