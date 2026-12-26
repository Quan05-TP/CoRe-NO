# A test of a spatial response inferred from the outside

The [design](PROTOCOL.md) and both control budgets are fixed. The H44
archive is open development data. The following new measurement packages
are reserved before decoding the field values for analysis or prediction.
Only descriptions, file headers, grid, dimensions and timing have been
inspected. The raw room and plate transfers have started. The fitted
proposal and exact source inventory are frozen, including the ablations.

## Selection and success rule

Use **Witness on Cover** for every primary comparison, including all
unfavorable conditions. Retain all 25 x 3 inputs per record. The primary
task is reconstruction (delay 0). Forecasting at delays 1 and 2 is
separate. Report all three. Retain the Cross and Even replicas on the
same windows. Compare first against the best procedure with exactly the
same readings, then against the best over the three allowed layouts at
the same report count. Include the strongest single common comparator
as a less conservative diagnostic. A smaller set of 75 distinct scalars
is presented to a fresh model on each invocation. Do not allow another
window or a different layout to act as context.

* Compare each learned reader at 16,384 updates and the 135 second
  budget. Evaluate eight seeds separately. Include the five neural
  controls in [the design](PROTOCOL.md), the slow and fast kernels,
  [Trace](trace.py) and its exact J0 variant, persistence, regression
  on all levels, regression on changes and simple spatial interpolation.
  Also include the tested marginal, deletion-weighted and conservative
  analytic estimates. Report training and inference costs separately.
  Use the time cap on each reader and account for preparation. A
  static fit does not get 135 seconds per latency to tune on this task.
  Keep any over-budget run visible and mark it.
* Compare all methods using the mean of per-episode 16-site RMS errors
  divided by the mean RMS of the observed true change within a panel.
  Never normalize a score by the amplitude of its own prediction.
  Positive gain is 100 times one minus the ratio of the two risks.
  A practical win requires all eight seed differences positive at both
  budgets. Where there are independent units, also require a positive
  lower 95% bound under paired draws of units and seeds, recomputing
  the leader in every draw. Any result without independent units
  remains descriptive, even if the seed signs agree. No claims of
  generality based on the total number of patches. Use 10,000 draws.
* Report confidence of improving on Hold, the actual fraction that
  wins, AUC, Brier score and error against Hold at selected fractions.
  Also score residual direction and the effects of removing or inverting
  the correction. A predictor that merely copies zero is insufficient.

## Observations and independent units

* **Archive.** Use all released H44 episodes and original targets from
  [H44](../alias44/TEST.md) with the exterior extension. Four measured
  ISOBEL rooms and 12 runs of porous convection, retaining the two paired
  planes and every original stratum. Keep the same two-system average
  as [H45](../kernel45/RESULTS.md). The panels are exploratory.
  Exterior digest `b1d975009afe7686d25dfef7cc784beaed584b9abd2c4917f88fc10b15455321`.
  Label digest `3b0bf548677f1a4004c36ebd69fb53ae4569bf15387cb89b65f38ae35eb591ee`.
* **Room.** Use [Haneda and Ren, raw measurements](https://zenodo.org/records/19656813)
  under CC BY 4.0. This is a new processing condition from **the same
  room** as [H38](../pulse38/RESERVE.md) and [H43](../design43/RESERVE.md).
  Report it as a repeat measurement check. At 48 kHz keep all native
  samples without a fitted filter. Use all four sources and horizontal
  planes at zero-based z indices 2, 8, 14 and 21. For each frame take
  disjoint point samples every 1 or 2 grid cells on a centered
  20 by 20 lattice, first index x then y. The start of each axis is
  floor of (length minus 1 minus 19 times stride) divided by 2.
  Use terminal indices 320 + 64j, j = 0 through 63, and time strides
  2, 6 and 12. This yields 6,144 records. Treat as a single room.
* **Plate.** Use [Kudela et al., Open Guided Waves](https://zenodo.org/records/5105861),
  CC BY 4.0, [measurement paper](https://doi.org/10.1016/j.dib.2022.108078).
  Use the normal component of the 100 kHz burst for all three impact
  conditions. Keep every window from the 483 by 483 raster with 1 mm
  native pitch. Use offsets from centers (x,y) in the product of
  {121, 241, 361} with itself. Start at center minus 10 times the
  spatial pitch in cells, with pitches 1, 2 and 4. Use terminal time
  indices 64 + 20j for j = 0 through 47, with time strides 1 and 3.
  This yields 7,776 records. This is one independent plate, across
  damage states. Do not pool these states as three experiments.
* **Solar.** Use [Riva, CO5BOLD surface magnetoconvection](https://zenodo.org/records/22281701),
  CC BY 4.0. Take the seven linked snapshots 0, 5, 10, 15, 20, 25,
  29 in that order. Use the fields for specific internal energy and
  vertical velocity separately. Use 0-based heights 20, 65, 100, 145,
  179 on the regular mesh and centers at 50, 150, 250, 350 and 450
  in both horizontal directions. Use the same centering rule and
  spatial pitches as for Plate. Keep all three five-snapshot windows.
  This yields 1,125 records per variable. This is **one** independent
  simulation. The gaps are irregular and large, roughly 6 to 11 hours.
  This is a stress test of missing temporal scale information. Internal
  energy per mass is distinct from temperature. Never give the velocity
  to a predictor of energy or vice versa.

All snapshots, pitches and positions are indexed from zero. Every
evaluation uses the final signed increment of its five snapshots.
Each test archive is reduced separately. No low-energy filter. New
single-object archives are informative transfer checks but cannot
certify broad replication. Anonymous reader input contains only the
75 scalars on the known relative geometry and the requested delay.
Source data remain in the experiment workspace.

## Code commitment

The [response library](laws.py) contains 393 oriented and diffuse
candidate processes. The [proposal](transport.py) combines likelihood,
leave-one-site-out residuals and transfer of residual correlations.
Open disables residual transport in the trained reader. Exact accepts
only exact matches. Reverse inverts the correction. Guarded applies
a learned abstention decision. NoWitness, NoProbe, NoGuard and DirectMix
are full refits. These remain separate from the nominee. Independent
reference scores for all measurements must be compared at the same
delay. Include either a failure or a verified negative result for every
reserved source. Never remove a panel based on outcomes.

* Measured data acquisition manifest `1ae7feb088d815bea326e7f96ce438c4ceb876498f29cc18d35afdfa2ad064ef`.
* Witness training manifest `6a81c7de372ae1ba5acd20544b2585adc0bc8926c19f1975466bb33961fabd95`.
* Witness training ZIP SHA-256 `0ee6e14e718123364c112977edcb1d12b5c8f5e96a9b10a57646bf3d88ab6ce9`.
