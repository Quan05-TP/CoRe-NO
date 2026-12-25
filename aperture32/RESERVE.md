# Post-H31 reserve for exterior reconstructions

The selection below is fixed after studying H29, single-system simulations,
and the H32 layout and shared-reader development trials. H30 evaluation
results have not been returned. H31 is frozen and has not been launched.
Only repository descriptions, file structure, seed and time metadata
have been used for the new selections. A distinct decision must choose
the methods, paired contrasts and clocks before scoring any of these
cases. No new target may be opened to select an acquisition strategy.

The goal is the signed change from +1 to +2 in the central 4 by 4. Exclude
the entire central 10 by 10 on a 20 by 20 grid through the cutoff 0.
Retain the 333 allowed scalar addresses at lags −4 to 0 in the curator.
Give any method exactly 75 of these, including the first 16 in the
[common pilot](data.py). Never give the solver name, time, unit, grid,
hidden velocity, source identity, depth, initial state or another view.
Access to the remaining 59 addresses may be selected after the pilot
only in the buffered acquisition comparison. This charges the transmitted
count, not the physical cost of retroactive sensing. The equal-information
comparison must use the same 75 coordinates for all methods per window.
Keep these comparisons separate. Never call an archive split unseen
physics when the same solver or law was used in development.

## New physical settings

* [TIDE](https://arxiv.org/html/2608.04222v1) has a
  [passive tracer](https://huggingface.co/datasets/ydai17/TIDE-scalar_sc1_256_fp64/tree/d6ce3abda4c5e688d0ee9ae187385cf769408122)
  and [stratified buoyancy](https://huggingface.co/datasets/ydai17/TIDE-stratified_reb40_256_fp64/tree/9c98b51380436a3f43650b037d80c6002a5ea2a7).
  Use theta and b respectively in native units. Include every available
  initial-condition group, eight per setting. The passive set omits
  number 6 and includes 8. Use the median valid seven-frame sequence
  by start index (upper middle for even counts), with each time
  difference in (0.100, 0.110) for theta and (0.125, 0.135) for b.
  The recorded timestamps are irregular. The starts from metadata are
  [72,222,366,511,652,784,884,1011] and
  [72,222,372,522,672,822,972,1122]. No bridging rejected frames.
  Slice at 32, 96, 160, 224 along each of three native spatial axes
  and preserve the order of the other axes. For each slice take the
  entire square, its central 128 square and its central 64 square.
  Use non-overlapping cell-center bins at each width. All 36 views
  share one realization. Different settings can share seed IDs.
  Neither field is the temperature of a convecting Rayleigh–Bénard cell.
* [The Well red supergiant envelope](https://polymathic-ai.org/the_well/datasets/convective_envelope_rsg/)
  at revision `6eae51fa43b0ae03bf98c64c4b8e1892278d0fab`.
  All three test files numbered 11, 17, 20. Read gas density alone.
  Treat **all three files as one simulation**. Use starts 12, 45 and
  78 and stride 1. Use the theta, phi plane at radial indices 24,
  48 and 72 if the recorded coordinates verify the inner radial range.
  From each plane take four non-overlapping 64 by 64 patches at
  theta indices 32 through 95 and phi starts 0, 64, 128, 192.
  Never interpret the outer low-density atmosphere as the target fluid.
  Report native density results on this spherical grid separately.
  It is a change in system, coordinate chart and scale.
  TIDE and The Well both publish the selected data under CC BY 4.0.

## Other trajectories from familiar systems

* PDEGym [Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer)
  and [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss).
  Use all remaining 308 entries in shard 2, zero-based IDs 7008 through
  7315. Check chunk offsets and initial state digests against the
  earlier studies. Use the [H29](../inverse29/RESERVE.md) times and
  projections. These are unused trajectory IDs in known archives.
* [PDEArena](https://huggingface.co/datasets/pdearena/NavierStokes-2D/tree/cd99556a883a20acb9102c1f4bfdfae66ae33495)
  unconditioned buoyant smoke at fixed force 0.5. Use the first eight
  official test files in lexicographic order after excluding every
  file seed in [the H18 comparison](../observatory/h18/smoke.py).
  Use all episodes, scalar density at indices 28 through 34. Check
  the scalar channel, clocks and shapes, and check initial hashes.
  Cluster by file even when all starts are unique.

Do not rank the one stellar simulation alongside independent ensembles.
The groups are not interchangeable replicates. If archive metadata or
file access prevents a selection, record the exception before running
a revised protocol. Preserve the other selections. Keep any field
arrays and all credentials out of Git.
