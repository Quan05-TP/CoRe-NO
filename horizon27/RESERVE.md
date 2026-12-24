# H27 · Blind transfer to different data producers

The [H26 provenance correction](../response26/LINEAGE.md) motivates this
additional trial. No H25 or H26 challenge scores have been computed.
The H27 inputs and targets have not been assembled. We inspected publisher
descriptions, sizes, HDF5 metadata, coordinate and mask support, archive
directories and OpenFOAM mesh and wall metadata to choose this design.
Some compressed containers also hold field bytes. No time series has
been scored, selected by response or used to develop a reader here.

## Observation and scoring contract

Freeze all H25/H26 networks and training-only calibrations. Use
**Observer.Flow.raw** with no new fitting. For these short records use
**Thermal1Now alone** for everyone, independent of panel. Some archives
cannot support a twelve-step lookback. This is a new fixed-layout test,
not a result for the adaptive pilot. Give everyone the identical
[75 scalar entries](../continuum25/arrays.json) from the same five
stored observations in the same order. Use no quantity in the central
10 by 10 at any time. No source label, timestamp, simulator parameters,
initial condition, other window, archive-level statistic, fit or retrieval
from these test sources. Predict the change from +1 to +2 on the central
4 by 4 in the resulting units. Expose only the 75 scalars for inference.
Do not train on the released training partitions of these sources.

Use finite disjoint means along each spatial axis, bins determined by
cell centers in the physical interval, unit weights for uniform sampling.
For a nonuniform axis use widths clipped to the domain, with faces or
adjacent midpoints as appropriate. A sampled element belongs to exactly
one bin, including elements at the edge of the hole. Cast the projected
field to float32 before differencing. Use stored order for both axes
except explicitly named x and vertical coordinates, which are always
first and second. Use no data-dependent flips, alignment, sign change,
normalization, sample exclusion or time interpolation. A failed check
is an incomplete panel, never permission to omit low skill.

## Independent sources

1. **Periodic**. [FM4PDE test](https://huggingface.co/datasets/XifengZhang/FM4PDE-pde-data/tree/f5407e93f3fcfef4dc569dee42996701f9ab55e4/wave),
   wave_test_10000-128-128_id.h5, first 528 starts (48 intact storage
   chunks), full_trajectory, frames 4 through 10 of 11. This is a scalar
   periodic constant-speed wave from a random initial field. It is a
   different generation method, not a test of recovering a random speed.
   Use native scalar units.
2. **Hamburg**. [Scandurra and De Villiers, QCFD](https://www.fdr.uni-hamburg.de/record/18557),
   both OpenFOAM simulations, Ra 1e8 and 1e9. Recover cell coordinates
   from mesh geometry and ownership. Use every consecutive window of
   seven sorted snapshots (9 and 3). Convert K by (T - 268.15) / 10
   using the published fixed cold and hot walls. Average windows within
   a trajectory and then give the two runs equal weight.
3. **Spectral**. [Schanzer, data 1](https://zenodo.org/records/10090744),
   resolution_tests_256x64.zip, 256x64_s3.nc only. Take all 19 complete
   nonoverlapping seven-frame windows starting at 0, 7, ..., 126 on the
   135-snapshot record. Use native theta, x and z coordinates of this
   single spectral run. Make no assumption about the equilibrium profile.
4. **Infrared**. [Crawford, thermal measurements](https://zenodo.org/records/17786223),
   thermal_20251130_033346.h5, one real laboratory run. Use every seventh
   starting index from 0 that admits a full seven-frame block in 9,373
   records, with no regime exclusion. Reconstitute sparse samples in
   NumPy row-major mask order (an explicit assumption unless documented).
   Use rows [46,146) and columns [73,173), a fixed fully covered 100 by
   100 square near the center. Convert Celsius to fractions of the
   100-degree setpoint. Surface temperatures only. This masks a square on
   the visible surface, it does not verify hidden subsurface dynamics.

**Maze**, complementary pressure control. [The Well](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze),
training chunks 3 and 4, all 200 starts, exactly the [pinned
revision](../observatory/h15/maze.py). Use pressure frames 46 through
52 to match the end of the previous stress test. Check earlier storage
groups. This is a new-start test in a familiar source.

## Decisions before results

Use the external endpoint, 300 metered A800 seconds and 32,768 updates,
eight paired seeds, 118 matched readers and the six additional classical
controls as in [H26](../response26/DECISION.md). At each budget compute
the difference in percentage points of skill relative to zero change
against the best eligible rival by panel. Also report the direct relative
reduction of mean 16-component RMSE. Show all eight seed contrasts.
Use 10,000 paired bootstrap draws for each panel, resampling starts for
Periodic and Maze and training seeds in common. Keep the thermal panels
**fixed**, including all their windows. Their intervals cover seed
variability only. Report all runs. For the four-source mean use one
quarter for each and choose the best rival anew in each source and draw.
Maze never enters this mean. Include the refitted no-phase and no-band
controls wherever available, and the calibrated reliability endpoint
separately. No selection by H25, H26 or H27 results.

Require eight positive seed differences and a positive lower endpoint of
the central 95% paired interval against the current strongest set on each
source and the mean under both budgets for a stable four-panel sweep.
Also show the matched set alone. Even a sweep does not establish
generalization to a population of new laboratory runs or new thermal
trajectories. In particular, 1,339 windows from a single recording are
**one recording**. Report this limitation independently of results.

No weights, raw archives, measurements, private data or credentials
will be published here. Publish code, checksums and summary tables.
