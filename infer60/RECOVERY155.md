# H154–H155 · Control commitment and the limits of amplitude calibration

[Reserved records](RESERVE153.md) · [Prediction manifest](probes154/sealed.json) · [Times](probes154/times.csv) · [Shared computations](probes154/common.csv) · [Audit](audit155.py) · [Historical measurements](probes155/audit.csv)

We computed all 341 columns of the earlier H149 protocol on every one of the eight new panels, two distances, two clocks and eight training replicates. The 256 files remain on shared storage. This stage has no target lookup. The source identifier is `ae2e43e5854862ebbdd527b9f13c45160b64851ec19d978ff8a1c9fd0b001839`. Control digest `36b87fb90538fc97ad1fdbf820d939c4e812550e605e7bc426daefb45441ea62`. Archive digest `3af581f76157d9dc9d42659441b769a2951e85c257bd2d557e5d346df74bfec7`. No control can be replaced by a tuned version after scoring. Controls remain comparisons even if another experiment changes the primary method.

## Retrospective study of amplitude errors

The numerical analysis here is restricted to **previously opened** H76–H79 and H140 recordings, using the first H53 replica. It uses 15 spatial predictors. A level over all 20 exterior proxy packets has a different conditional distribution from a level learned separately for the hidden patch. To quantify the shift, compare two experiments.

* Fit one scalar $w$ per recording and method on the 20 translated exterior examples. Divide predictions and responses by the same observable size for each example. Minimize the sum of unsquared residual norms by 24 derivative bisections on $[-2,3]$. Two additional fits use a quadratic penalty about one or zero, with a smaller range $[0,2]$.
* For diagnosis only, choose one scalar in $[-8,8]$ per recording using **all** its true target responses in native units. This fit may couple requests, so it is strictly excluded from every estimator. Compare also the per-query projections on $[0,2]$ and the entire line. These computations use the true answers to bound what could be achieved with fixed directions. They provide no evidence of whether the optimal scale can be inferred.

| Far panel | Method | Original | Exterior fit | Median exterior scale | Median target scale | Target fit | Per-query unrestricted |
|---|---|---:|---:|---:|---:|---:|---:|
| Wake | OnlyPast | .6951 | .8776 | .4250 | 3.0953 | .3336 | .2634 |
| Wake | AKR | .7945 | .8509 | .7201 | 3.1053 | .4646 | .2504 |
| Layer | Smooth | .9291 | .9289 | 1.0071 | .6561 | .9020 | .6704 |
| Layer | OnlyPast | 1.6812 | 1.6818 | 1.0054 | −.0565 | .9667 | .7004 |
| Scatter | H53 | .8670 | .9040 | .9818 | 1.0227 | .8034 | .4991 |
| Thermal | H53 | .9876 | .9954 | .2873 | 1.2275 | .9677 | .8561 |

On Wake the proxy loss prefers shrinking an already underpowered estimate. Even the sign can differ on Layer. Scatter exposes a separate issue. Its median fitted amplitudes are relatively close yet the per-request lower bound is far from the achieved error. A single scale can fix little there. The results qualify the interpretation of the [segment diagnostic](RUN150.md). Simple changes in the direction of correction create large theoretical room, but the historical ranking at a different location does not tell us how to move. At the near distance and on the other panels use the complete CSV. The proxy loss, median and target objective use different normalizations as documented. The median of the target scales is descriptive only. The value of a per-record fitted scale on a single-query record is especially optimistic.

[Diagnostic manifest](probes155/manifest.json) · SHA-256 `e7840f5d438eda52c0f06beb40582db05a9397a5efe7cef7a1212dab7af8b819`.
