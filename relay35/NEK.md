# Long-lag thermal challenge before looking at outcomes

Add the [Samuel and Bode BLASTNet natural convection dataset](https://blastnet.github.io/rayleigh_benard_convection)
from the no-slip NekRS simulations. See the [data description](https://blastnet.github.io/assets/json/roshan2024/canonical-rbc-dns-c0r0-info.json),
[distribution](https://www.kaggle.com/datasets/blastnet/canonical-rbc-dns-c0r0)
and [paper](https://doi.org/10.1017/jfm.2024.853). Respect CC BY-NC-SA
4.0. No field data in Git. Five Rayleigh numbers, 10^5 through 10^9,
fixed Prandtl number 0.7. Use C0 through C4, snapshots with global IDs
0 through 6 only, preserving time order, one seven-frame span per
condition. Spacing is 50 in the first four and 20 in the last. The
different spacings confound comparison of Rayleigh numbers. Long
intervals can destroy forecast skill even if the correct evolution
operator is known. This tests out-of-distribution failure detection
separately from shorter horizon transfer.

We checked official metadata, file sizes, byte ranges and grid extents
and used short runs at the beginning or end of the first C0 temperature
file and around one candidate stride to infer the vertical ordering.
No selected tile outcome or model prediction informed the design.
The 2049 by 2049 by 1025 grid has two periodic directions of size 4
and a bounded vertical direction of size 1. Check that the unit and
zero plates delimit every 1025 consecutive temperatures. Interpret
the other two dimensions as outer and inner horizontal axes in storage
order without assuming a preferred direction.

For each condition use temperature alone. On the plane at outer
index 1024 take horizontal index sections [0,512), [512,1024),
[1024,1536), [1536,2048) along the inner horizontal axis. Average
the 1025 vertical nodes to 1024 cell midpoints and keep all of them.
Transpose nothing after mapping to horizontal and upward coordinates.
The grid steps are 2 to 1, so these are physical squares. Also take
an interior box with horizontal indices 992 to 1055 inclusive on each
axis. Within that box use horizontal planes at z indices 128, 256,
384, 512, 640, 768, 896 and both the full width 64 and its central
32. For the local vertical comparison take the same heights and
widths at outer index 1024 with twice as many vertical cells centered
at the stated height. Keep the 28 local views and 4 domain views
per condition (160 windows). These overlap. Evaluate every view and
show separate orientation and scale results. This is **five cases
of one solver**, with no uncertainty estimate over hypothetical new
simulations. No empirical claims about laboratory transfer.

Use the same depth, 75 readings, centered hidden ten by ten, signed
increment, fixed/timed nominees, raw and calibrated comparisons as
for the main H32-35 reserve. Preserve the separate reservations
and macro scores there. Pool neither observations nor answers between
views. Include this extension in prediction commitments prior to any
new scores. If a necessary source is inaccessible report that and
keep the original nine panels intact. If there is a format discrepancy,
record the change in a separate document before scoring.
