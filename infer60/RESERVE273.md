# H273 · Out-of-source check after the H269 results

[Prior commitment](RECORD268.md) · [New collection](https://huggingface.co/datasets/Lai-PY/DyMixOp-Benchmarks/tree/44e062ad68f173a855a51c2660a4ff4d08253181) · [DyMixOp paper](https://arxiv.org/abs/2508.13490) · [Authors' code](https://github.com/Lain-PY/DyMixOp)

The first eight-equation paper transfer and the separate FNO-style release have already been scored. They can only be development or diagnostic material for a revised rule. Before accessing field data here, reserve three files from the DyMixOp benchmark, whose release metadata labels it MIT. Only file listings, catalogue entries, paper and README information have been used. Process exclusively on the cluster and publish methods and aggregate summaries without the original arrays.

| Variable | File prefix | Published rows | Our primary split |
|---|---|---:|---|
| Horizontal component of two-dimensional Burgers | 2dBurgers | 1,200 | last 200 |
| Two-dimensional vorticity | 2dNS | 1,200 | last 200 |
| Density in compressible Euler with curved Riemann data | 2dCE-CRP | 1,430 | last 200 |

Use the indicated scalar only, the first 15 stored times, stride one and floating-point observations converted to float32 for all methods. For Euler use the exact 64×64 sublattice of even indices on both axes, without interpolation. For every other source use native 64×64 sampling. Use the H188 gap 14 geometry and both requests at stored time indices 13 and 14. Spatial orientation follows the logical field axes in the paper's data files after reversing HDF5-encoded MATLAB dimensions. Resolve metadata or dimension discrepancies explicitly and never use the answer values for that decision. These are predeclared transfer slices, not a claim of following an official rollout split. Keep the nominal training data out of fitting and selection. Check input and initial-field uniqueness against earlier data. A duplicate source qualifies only as replication and will be disclosed. Do not remove a system due to a poor score.

The new file source tests transfer across generators and observation spectra. Burgers and vorticity are not new laws. Euler tests qualitatively different dynamics from the H246 training simulators. Do not represent the publisher as validating the new observation experiment. Evaluate shape, full change with a common level and verification of the gain over zero, separately by system. Use eight paired seeds when training is required, independent 2,048-step and 34-second training tracks, identical sensor budget without metadata, and 10,000 paired resamples. Describe shared compute and distinct implementation costs. Freeze the reader, controls, candidate and prediction hashes **before** opening any of these responses. Repeat and negative cases stay in the record. Any change motivated by a result here will use new tests. No claim of guaranteed recoverability or universal superiority.
