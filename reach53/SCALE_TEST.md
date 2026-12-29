# Spatial scale at transfer

Freeze this study after an [exploratory comparison](SCALE_SCREEN.md) on
old CUT rows and before reading any new numerical fields. File lists,
headers, byte offsets and clocks have been inspected for feasibility.
The additional local seed check is ongoing. Do not change this plan
on the basis of its outcome. Preserve the previous tests in full.

## Question

Does normalizing local differences by a range estimate derived entirely
from measured traces make a signed spatial reconstruction more transferable?
On a trajectory of the form A f(k x, t) with smooth spatial dependence,
local first differences divided by their sensor separation have leading
order A k. Within the same section, ratios of derivative energy to
fluctuation energy remove A. This argument does not estimate a unique
wavenumber from an aliased or multi-frequency process. Use separate
empirical scales for the level and for the temporal increment. The latter
matters because a stationary gradient can dominate the former.

**Wavelength** is fixed in commit 3bdf517. It uses measured edge secants
and relative positions in target-pitch units. It standardizes edges by
a stabilized RMS derivative-to-field ratio. Pass range descriptors to
the gates and restore the mean-free component of the output by the
increment ratio clipped to [0.05, 2]. Train with the Focus objective.
The full input, including 75 values and the clocks, is identical across
readers. The true spatial pitch, simulator, absolute location and target
labels are unavailable. No transfer-time refit or test ensemble.

Compare **all eight** scale variants including matched zero descriptor,
raw edge, feature-only, partial multiplier and old objective variants.
The other 70 readers are the full CENTER set with their frozen weights.
Six analytical methods have no training. Use the exact same 2,097,152
synthetic rows, tuning and validation sets and minibatch sequences as
the original H53 run. Six tuning paths per new model, the same three
rates and two seeds. Eight final seeds, 135 A800 seconds and 16,384
updates from the same optimizer path, single fit per device. Include
model preprocessing in the time clock. Record inference separately.
The comparisons match observation count and training clocks, not FLOPs.
Only a local diagnostic may use shorter training.

## New validation records

Use all rows specified below. Every panel receives weight 1/5.
Use different records from the earlier studies. Some PDE families,
archives and parameter files recur. No claim of a new governing
equation on all five panels.

* Scatter. [The Well acoustic inclusions](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions)
  validation chunk 34, all 100 pressure trajectories, frames 44–50 inclusive.
  Pitches 1, 3 and 6. Cluster by trajectory.
* Rolls. New free-slip layer parameters (34000, 60000, 84000, 132000,
  180000, 210000) crossed with Prandtl (0.92, 1.54, 2.72, 3.42).
  Two starts per pair, seed 11790541 + 1871 i in lexical Cartesian order.
  Same temperatures, wall, time, mesh checks and windows as [CENTER](CENTER_TEST.md).
  Group by the 24 pairs.
* Plume. [Conditioned NS smoke](https://huggingface.co/datasets/pdearena/NavierStokes-2D-conditoned),
  the 20 training files in center_data.SMOKE, rows 8–15, frames
  25–31. Pitches 1 and 3. Group by file.
* Reaction. [The Well Gray–Scott](https://polymathic-ai.org/the_well/datasets/gray_scott_reaction_diffusion/)
  species B, all 20 validation rows of all six parameter groups.
  Use frames 44–50, pitches 1 and 3. Keep quiet trajectories. Cluster by
  parameter file and check sensitivity to grouping by row across files.
  Six parameter settings limit formal interpretation.
* Active. [The Well active matter](https://huggingface.co/datasets/polymathic-ai/active_matter)
  scalar concentration. All validation trajectories across 16 files,
  frames 34–40, pitches 1, 3 and 6. Group by parameter file.
  The earlier project used the Gray–Scott and active matter test splits.
  These are new validation IDs from those sources.

Use the last five frames for the packet builder and the last two for the
increment, with the CUT quarter/midpoint rule at each pitch. Center
4 by 4, twelve simultaneous layouts with gap 4, 8, 14 and both spacings
and time steps. Retain the full increment and its centered pattern.
Record exact starting-array and window collisions. If starts recur,
report them, keep all rows and withhold a clean five-panel claim.
The same applies to invalid fields, duplicate target blocks and incomplete
panels. No data-driven replacements. Record all prediction hashes and
publish their combined digest **before** transferring the answers.

## Primary tests

The scoring, denominators and clock definitions follow [WITNESS](WITNESS_TEST.md).
Use 10,000 paired bootstrap draws over seeds and clusters (seed 5497513,
then 5497514 for alternative grouping). Every comparison uses the
per-panel minimum of the specified rivals, reselected separately for
each bootstrap sample, metric and seed.

1. Compare Wavelength against the entire pre-existing 70, both clocks,
   all layouts and gap 14. Require positive 95% lower bounds for spatial
   gain in all four macro comparisons, at least six paired seed wins each,
   and a full-error ratio upper endpoint at most 1.01 in each. Require
   the same two or more panels positive by spatial lower bound across both
   clocks on all layouts. Repeat macro checks under alternative grouping.
2. For an architectural superiority claim require the same comparisons
   against **all 77** rivals. Do not infer this from item 1. For a mechanism
   claim additionally require positive all-layout spatial lower bounds over
   UnitLength, NoContrast, ScaleOnly and EdgeOnly for both clocks.
3. Report per-panel gaps, signed alignment, amplitude and risks against
   NoProductFocus, RelayPlain, DeepONet and AKR. Report by acoustic
   pitch and thermal interval, especially the shortest. Quantify the
   first two nonconstant modes. These are secondary descriptions. Do
   not substitute a favorite setting, simpler winner or a post-test
   subset for the complete test. This experiment measures reconstruction.
   It cannot establish superiority of an acquisition policy.
