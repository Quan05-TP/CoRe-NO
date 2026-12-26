# A separate test of buoyant transport

[Original reservation](RESERVE.md) · [Development-only result](EXCHANGE.md)

Reserve two additional public simulations before accessing their test
signals. H41 is training and H42 is queued. Keep them separate from
the original samples, use exactly the same H43 proposals and outcomes,
and publish their losses even if they underperform. Neither source
is a physical measurement. Do not count nested blocks, times, cell
sizes or adjacent spatial positions as independent experiments.

## Temperature in rotating convection

Use all nine runs of T. Joshi-Hartley, [Heat Transport and Dissipation
in 2.5D Rotating Internally Heated and Cooled Convection](https://zenodo.org/records/15837413),
CC BY 4.0. The simulations are selected by the source authors for
their figure 3. The first column is a short invariant axis. Reconstruct
the Y–Z grid from all processor pieces of the final snapshot set
using their local offsets. Use the first X index of Temp, with the
vertical coordinate first. No pressure or velocities. Temperature
is a scalar on the native grid, with uneven vertical spacing.
These are index-space observations. Do not interpolate across
the unobserved region. Report the range of clock spacings per run.

Keep the last 256 consecutive output frames of each run. Split into
eight disjoint 32-frame blocks. Take the opening 7, 13 or 25 frames
at strides 1, 2 or 4. Use centered vertical extents 20, 40 and 60
native samples. Use the same number horizontally, with centers
at floor(j times the horizontal count / 8) for j = 0,…,7 with periodic
wrap. Average each disjoint tile into a 20 × 20 field by equal weights
per sample. This yields 576 windows per run and 5,184 total. The
data files have a changing time step. Interpret strides in snapshot
indices. This is an out-of-distribution test of dynamics under
unobserved rotation, heating and source-dependent discretization.

## Speed near a heated cylinder

Use Garth and Wetzels, [Heated Cylinder 2D](https://zenodo.org/records/16841901),
CC BY 4.0. Use all 23 runs of the Gerris simulation. The reported
variable is speed, not temperature. The archive includes time zero,
a nameless empty file and 100 later time levels per run. Use only
the 100 later levels in increasing time, four disjoint blocks of
25, the same strides and widths, and five positions with origins
at the center and the centers of four image quadrants. For a
256 by 128 image the centers in row, column order are (128,64),
(64,32), (64,96), (192,32) and (192,96). Use disjoint cell averages.
This gives 180 windows per run, 4,140 total. No filtering by
speed, obstacle location or observed errors.

## Access

Before this note we opened archive directories, metadata, virtual
dataset shapes, time coordinates and a processor file for its
metadata only. For the cylinder we inspected headers of the empty
entry and the discarded time zero frame in run 21. The latter
includes a VTK range attribute. No field was decoded for design.
The metadata list hashes below cover the JSON list of file name,
raw size, compressed size and local header offset in directory
order before decompression. Confirm lengths and ZIP member CRCs,
record content hashes and lock the two new panels separately. All
answers remain local until the prediction receipt is committed.
The original reservation stays in force even if transfer fails.

|Record|ZIP bytes|Directory SHA-256|
|---|---:|---|
|15837413|5745705783|c19dbf7fbe4eb97da49973c74d9410b2da97b488c29bd51df1de808b194d263e|
|16841901|249328884|d31191890a6c409ebe51c68a4365ecd7f97387b2934e6cb9de6b768f412468c4|
