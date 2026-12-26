# Instrument transfer to measured fields

[Schedule](schedule.json) · [Generator](protocol.py) · [Source](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/tree/171ca0ef05e3ea13047f0c6d1fe31ec8fb561a38)

Before decoding any fields, reserve 18,360 windows from Hu et al.,
[RealPDEBench](https://github.com/AI4Science-WestlakeU/RealPDEBench)
under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
We inspected metadata, split lists, shape integers and the first 4096
bytes of the first real Arrow shard per setting. Prefixes may include
some first-sample bytes. H38 and H41 are both fixed and unscored.
This research task differs from the official forecasting and
[missing-data](https://github.com/AI4Science-WestlakeU/RealPDEBench/blob/main/realpdebench/utils/eval_missing_observations.py)
protocols. Only derived measurements and scores are used internally.
Publish code and summary data, keeping field archives outside Git.

|Measured scenario|Signal|Trajectories|Windows|
|---|---|---:|---:|
|Combustion|observed intensity|30|5400|
|Cylinder|v|20|3600|
|Controlled cylinder|v|20|3600|
|Fluid-structure interaction|v|12|2160|
|Foil|v|20|3600|

For the four velocity scenarios take all in- and out-of-distribution
real parameter test lists. Retain the parts separately. For combustion
both lists are empty, so take all IDs in the real test index.
Intensity cannot stand in for temperature, nor velocity for pressure.
The five panels do not constitute five independent PDEs.

## Frozen sampling rules

For each ID take sorted unique starts from its real test index with
25 frames available within 2001, 3990, 3990, 2173 and 3990 frames
respectively. Use ranks floor(j (n − 1) / 3) for j = 0,1,2,3. If
there is any overlap, use the earliest four nonoverlapping blocks.
Only combustion 40NH3_0.85.h5 needs this fallback.

Use seven frames with gaps 1, 2 and 4. Use square widths 20, 40, 60
at the center and the four edge midpoints. Average disjoint bins to
20 × 20. Use H41's Thermal1Now instrument, 75 exterior reports and
160 strip increments, evaluating the central 16 changes from frames
5 to 6. Keep all windows. Cluster by run, joining FSI triplicates.

The [overview](https://realpdebench.github.io/datasets/) lists 128 ×
256 real cylinder grids and 2173 FSI frames. In the first Arrow rows
both cylinder scenarios have 64 × 128 values and FSI stores 4346
frames. The total real foil count also differs. Use the stored grids,
the published real test indices directly and the smaller time bound.
Verify each record. No assertion about the physical time conversion.

The schedule digest is
`cb07eb3fc40f24b0d4648c69ad878107895ed913b194a4b1f6af6b7431d507c5`.
Keep answers separate, report failures before release and fix models
and decision rules before opening these observations for inference.
