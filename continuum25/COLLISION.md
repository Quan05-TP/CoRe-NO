# External test on colliding thermals

Supplement the [reserved cases](RESERVE.md) with **all 23** NetCDF
trajectories from [this release](https://zenodo.org/records/19889471)
(CC BY 4.0). This is a new convection application in the
[MATEY paper, Appendix A.1.1](https://arxiv.org/html/2412.20601v1#A1.SS1.SSS1).
Only a small subset of that paper's 4,096 runs is public. Our custom
exterior-only task differs from the full-information forecast task.
We have checked the file list, storage size and classic NetCDF header,
not any prospective examples, before specifying this test.

* Use offsets 0, 340, 680 and stride 20 in the stored time dimension.
  Each of 69 queries consists of one disjoint window of 15 samples
  separated by ten physical seconds. As elsewhere, readings stop at
  index 12 within the window. Score the change from 13 to 14. No
  record at a different cutoff may affect an individual forecast.
  Do not assume that every pair of thermals collides in the center.
* Read only potential temperature, the hydrostatic potential
  temperature and the time coordinate. Use the
  [authors' convention](https://github.com/ORNL/MATEY/blob/6f2ef0a95bdb3dc1baf510642b9d2bce84397969/matey/data_utils/netcdf_datasets.py#L263-L271).
  Form the perturbation about the given 300 K background, convert
  to the common dimensionless scalar as 0.5 plus perturbation divided
  by 50 K. This uses only a priori units and twice the largest
  specified initial amplitude. No snapshot-dependent normalization
  by hidden cells. Report physical RMSE as well. Horizontal index
  first, warm side first vertically. Average each native cell once
  using bins of the center into a 20 by 20 grid. The central 10 by
  10 square is never measured. Use the same layouts, 16+59 budget,
  model weights and restrictions as in the main reserve. Every
  comparator receives identical numbers.
* Verify each header, byte range, record time and finite projection.
  Check for the two thermal signs and their vertical order at time
  zero using only the exterior. Hash projected traces and references
  separately. Preserve original identities and cluster the three
  windows by file. Test for duplicate exterior starts and merge their
  units if found. Record any missing runs without substitution.
  Evaluate as a separate transfer panel. No merging with the fixed
  porous grid or single DNS trajectory. All layouts and weights are
  selected without test outcomes and locked before prediction.
