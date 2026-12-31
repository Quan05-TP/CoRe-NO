# H114 · At what spatial scales does exterior recovery fail?

[Predictor](PROTOCOL106.md) · [Analysis](bands114.py) · [Per-replicate scores](probes114/bands.csv) · [Means](probes114/average.csv) · [Different assumptions on wave phase](DEVELOP112.md)

These are development results on twelve previously opened systems. Each of the eight time-selected replicates supplies predictions separately. Use an orthonormal separable type-II cosine basis on the 4 by 4 target. The constant is excluded. Group frequencies by the sum of the two indices, obtaining two linear-like modes at sum 1, three curvature modes at sum 2 and ten other modes at sums 3 to 6. These are finite-patch spatial directions. They are not eigenmodes of an unknown evolution operator. Code checks idempotence and resolution of the contrast space.

For each band, concatenate the physical response across queries to report the fraction of squared energy, cosine with the prediction, and ratio of prediction to target norms. The score is instead the sum of patch RMS errors divided by the sum of true RMS over the same band. The whole-patch score need not be a weighted sum of band scores. The table gives the mean over training replicates. Identical targets across both gaps provide a distance control.

| Panel | Gap | Band | Energy | Cosine | Amplitude | Error |
|---|---:|---|---:|---:|---:|---:|
| Scatter | 14 | Sum 1 | .8693 | .3873 | .4271 | .8435 |
| Scatter | 14 | Sum 2 | .0914 | .2130 | .2657 | .9623 |
| Scatter | 14 | Other | .0393 | .0957 | .1458 | .9835 |
| Scatter | 14 | All | 1 | .3669 | .4075 | .8578 |
| Scatter | 4 | All | 1 | .8509 | .8130 | .3691 |
| Thermal | 14 | Sum 1 | .4771 | .0325 | .2484 | 1.0222 |
| Thermal | 14 | Sum 2 | .2696 | .0207 | .0680 | 1.0053 |
| Thermal | 14 | Other | .2534 | −.0253 | .0347 | 1.0030 |
| Thermal | 14 | All | 1 | .0227 | .1761 | 1.0115 |
| Thermal | 4 | All | 1 | .2964 | .4784 | .9032 |
| Drop | 14 | All | 1 | .0150 | .0922 | 1.0380 |
| Vortex | 14 | All | 1 | .0345 | .0301 | 1.0000 |

For squared error, an oracle scaling a fixed nonzero predictor by one scalar would choose the cosine divided by the amplitude. At the long gap even this intervention on the whole Thermal prediction can explain only about .05% of response energy for a representative cosine of .023. In contrast the Scatter prediction has useful directional information. The pooled cosine does not settle local identifiability, the sign on any specific request, or the best achievable RMS. An abstention rule could remove some failures without identifying any new propagation law. Report retained energy and comparisons with a zero change alongside any result of that kind.

All statistics were computed on the cluster. The [H107 development limitations](DEVELOP107.md) apply. Summary archive SHA-256 `5b58d8188ccfb37b2aecacd0489505981bbe66dad161caf14ec2a092ca10e72f`. For source readout of H111 and H113, [queue114.sh](queue114.sh) runs the opened panels after the corresponding selection.
