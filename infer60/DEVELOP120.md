# H119–120 · Does success on an equally distant exterior target transfer?

[Source verification](audit119.py) · [Spatial prior](prior119.py) · [Space-time library](fil120.py) · [Cross-check](dev120.py) · [Macro scores](probes120/macro.csv) · [Individual systems](probes120/development.csv)

## The common prior

Before the new comparisons with the frozen H53 prior, we [audited](probes120/audit.csv) every one of the 1,440 precomputed training and validation blocks. The archive uses 1,024 pairs per block. We checked the source records and feature hashes, historical signed features, normalized exterior labels, and packet alignment. For blocks based on ordinary inputs we also checked that the saved non-pair features agree bitwise with the earlier feature tape. For each block a rotating one-sixteenth sample of cases (128 individual inputs) was replayed through the ATen CPU inference path. The largest absolute difference on those frozen predictions was zero, the largest scaled discrepancy on signed features was below 9.0e−8.

A stricter initial test stopped cache construction on discrepancies in *invariant summary features*. Recomputing centering on different backends can materially change the log ratio or correlation of nearly constant fields. Across 1,440 × 2,048 × 21 × 14 context entries, 56 exceeded a scaled tolerance of .00015 when recalculated on CPU, with maximum 11.615 or less. Thirty of these were exposure summaries on exactly constant packets. We retained the original common training tape and did not recompute any features selectively during training. The [independent audit](audit119.py) records the discrepancy, including for the blocks cached before the initial interruption. A summary that depends heavily on roundoff is a risk on new systems.

[Direct prior performance](probes120/prior.csv) on 12 old studies at the fixed clock was .887996 (sd .002498 across eight seeds) at gap 14 and .440361 (sd .001250) at gap 4. Historical proxy errors were .858447 and .438761. The mean conceals mismatch. On Thermal the far exterior ratio is about .695 against .989 at the interior.

## Cross-time transfer at matched distance

Use two recent increments observed at different times. Fit the incremental covariance over space and time as a mixture of Gaussian or Matérn 3/2 correlations in the coordinate $x/\ell-vt$, multiplied by a separable Gaussian decay over time. Motion, length, shape and noise are unknown. The historical likelihood uses pairs of 33-site windows five and ten stored ticks apart. Evaluate each pair in spatial contrast coordinates for each time, then normalize out its overall amplitude and temper the scores over the record. The packet likelihood uses 33 present and nine previous increments with separate offsets. No instantaneous test label enters the fit. A positive weight for one motion is conditional on this family, without a uniquely recovered physical velocity. This diagnostic uses a subset of the available historical readings.

For each of four sides, withhold the four stations nearest its midpoint. Exclude all locations within a strictly smaller maximum-coordinate distance than the gap from any withheld point. This leaves 16–17 current stations at gap 14 and 25 at gap 4. Refit on these and the previous increments at their pilot subset. Compare the four spatially centered increments. Replacing all three times where present at the withheld stations changes those predictions by at most 1.68e−12 relative to the peak reference on the sampled [48 checks](probes120/omission.csv). The internal task uses all paid points. Its shape, surrounding angular coverage, and distribution can differ from the side challenge.

| Option | Far exterior | Far interior | Near exterior | Near interior |
|---|---:|---:|---:|---:|
| Motion and static mixture | .94280 | .90341 | .59604 | .53167 |
| Without earlier history | .94763 | .90659 | .59592 | .52038 |
| Stationary | .95135 | .89470 | .57825 | .50879 |
| Reverse historical velocity | .94299 | .90336 | .59638 | .53143 |
| Reflect velocity after fitting | .94299 | .91698 | .62929 | .62329 |
| Zero | 1 | 1 | 1 | 1 |
| Mix by withheld-side errors | — | .89537 | — | .50392 |
| Also shrink by confidence | — | .89545 | — | .52406 |

The far ordering of movement versus stationarity is reversed between the two tasks. Changing only the direction of earlier motion has almost no effect. The reflection after fitting tests the signed current readout. On these development systems it has a larger effect than the historical direction. We exclude this direct propagation rule from the primary choices. All rows share the earlier [development limitations](DEVELOP107.md). The new public reserve does not enter any of them.

[Summary hashes](probes120/manifest.json) and archive SHA-256 `13f19f11c94320b8ee91fad37c1de3966bf6cec9e13cfe57203986a0a17d3c56`.
