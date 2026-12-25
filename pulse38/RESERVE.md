# Prospective acoustic and laboratory flow series

The H31 predictions are public, its readout is running and H36 is
training. There is no result from either used to select the following
cases. We examined the data cards, measurement coordinates, file
headers, byte extents and chunk layout. The 1,536-byte HDF5 prefixes
for the measured room can include an initial fragment of one signal.
No signal was decoded to pick these settings. A fresh comparison must
choose its procedures before releasing the observations. Retain all
listed cases, including low-energy times. Stop on a nonconforming
archive and document any changes before computing scores.

Each record is a 20 by 20 plane over seven times. The entire central
10 by 10 square is hidden. The only query input is 75 exterior
readings under [Thermal1Now](../relay35/guard.py) through frame 4.
The hidden response is the signed change from frame 5 to frame 6 in
the central 4 by 4. Retain all 160 native changes in the same strip as
[H31](../resolve31/DECISION.md). No target-domain adaptation across
queries and no physical metadata. No target used for fitting or
algorithm selection. Within every case each model receives the exact
same readings. One scalar filtered at one site counts as one report.
Keep the raw sampling rate, FIR support and grid averaging separate
from the transmitted count.

## Measured acoustics

Haneda and Ren, [3D Meshgrid part I](https://zenodo.org/records/17051811),
[measurement procedure](https://yh-audio.github.io/meshgrid-ir.html),
CC BY 4.0. One measured room, all four speaker positions. The release
is postprocessed, not a raw measurement of pressure in SI units.
Use the processed 16 kHz responses without cross-sensor filtering.
Grid 48 by 51 by 26 at 2 cm spacing. Take planes normal to z at indices
6, 12 and 19. Within each take 20 by 20 crops at lower left (0,0),
(28,0), (0,31), (28,31) and (14,15), in x,y order. Use data indices
starting at zero throughout. Apply one causal 17-tap Hann FIR with
2,800 Hz cutoff and unit DC response to every channel. The observation
cutoffs are 96 + 8k for k from 0 through 31 and sample strides are
1, 2 and 4. There are 5,760 windows. Show the fixed stride and
first vs last 16 cutoffs separately. No alignment to a measured peak
or subtraction of a fitted propagation delay. Never count 60 source
and tile combinations as independent rooms.

## Replicated simulated rooms

Matthesen et al., [SpaDenRIR](https://zenodo.org/records/21618947),
CC BY 4.0. Reserve 032 through 063, disjoint from the 000 through 031
in [H36](../reach33/ROOMS.md). Keep its exact plane, grid ordering,
causal 25-tap instrument, all five sources, two strides and 16
cutoffs. Confirm disjoint room indices. 5,120 windows, 32 clusters.
This is a fresh set of rooms under a familiar simulation law.

## Measured thermal convection

Sharifi Ghazijahani, [Rayleigh–Bénard convection in a large aspect
ratio cell](https://zenodo.org/records/16793826) and
[paper](https://doi.org/10.1063/5.0191403), CC BY 4.0. Three laboratory
experiments at different Rayleigh numbers (9.4 × 10⁵, 2.0 × 10⁶
and 5.5 × 10⁶) with 20,000 time frames at 10 Hz. The observable is
vertical velocity w on the horizontal midplane. We assess the
dynamics of the flow, not the temperature. No inference across
independent replications of a Rayleigh number.

Use the recorded x and y axes (208 by 174), centered square crops
with sides 160, 80 and 40 cells, and non-overlapping cell averages.
Use cutoffs 512 + 1,024k at k = 0,...,18 and strides 1, 3 and 6 in
stored frames. Keep the 513 windows together by experiment. Report
each Rayleigh number, crop width and stride. If there are missing
PIV vectors, average the finite samples in the same cell, log counts
and stop if an entire required cell is missing. Never interpolate
from a hidden region into exterior readings. These are correlated
views of three runs. Quote descriptive skills separately from the
replicated simulated-room comparison. No pooled gain can establish
success on independent temperature fields.

Use range reads with exact extent checks. Retain raw range digests
and separate hashes of all observation and response records. Store
no raw signals, credentials, private addresses or target arrays in
Git. A byte-range hash does not authenticate the unseen file suffix.
