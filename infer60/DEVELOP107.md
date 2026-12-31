# H107 · Is the failure in fitting, selection or transfer?

[Code](diagnose107.py) · [All twelve development systems](probes107/development.csv) · [Transfer bins for the first seed](probes107/bins.csv) · [Locked experiment](PROTOCOL106.md)

This diagnosis uses earlier outcomes only. It changes no H106 settings. Cluster summary archive SHA-256 `d303fcd10d7d8de485e5e267101794c9a4952dd709d33eecdc02372742d6115b`.

## What can the six state fits express?

The outcome is the centered increment error at gap 14, summed over requests before division by the sum of target RMS magnitudes. The scores average eight source replicates at the time clock. Base is the spatial continuation before applying the state update. Raw is the mixture of the six states fitted to the measured exterior. The remaining three columns use the **true hidden answer** for each request. They describe limitations of these particular decisions and are ineligible for deployment.

| Earlier panel | Base | H106 | Raw | Best of six | Best of six or base | Best line segment |
|---|---:|---:|---:|---:|---:|---:|
| Scatter | 0.85834 | 0.85784 | 3.62078 | 1.24820 | 0.75254 | 0.54510 |
| Thermal | 1.01149 | 1.01154 | 1.19299 | 0.96205 | 0.90500 | 0.88372 |
| Drop | 1.03799 | 1.03799 | 4.88766 | 3.89972 | 0.98951 | 0.77776 |
| Elastic | 0.05754 | 0.05754 | 8.70397 | 8.29125 | 0.05754 | 0.03326 |
| Internal | 0.82290 | 0.82291 | 3.21987 | 1.77978 | 0.76384 | 0.53011 |
| Exchange | 0.88770 | 0.87918 | 1.51425 | 1.00445 | 0.68911 | 0.62455 |
| ZK | 0.84970 | 0.26150 | 0.35398 | 0.25795 | 0.20481 | 0.15070 |

On each segment from the fallback to a fitted state, the last column projects the answer onto that segment and takes the smallest residual across all six projections. In this restricted class, even a perfect selector forced to choose a single unmodified state fails to match the spatial fallback on Scatter. A method that can reject or rescale the state has substantially more room. An oracle can obtain gains even from random directions. This experiment does not show that the required choice is predictable.

For Thermal the problem includes **transfer of a law across time**. As successive diagnostic screens, require history fitting error below .003, held-out history error below .44, packet error below .014 and peak clock weight above .5. The surviving fractions of target RMS mass are 66.177%, 66.177%, 0.441% and 0.061%. The fitted state is often consistent with earlier exterior measurements yet inconsistent with the immediate observations. On Scatter even the initial screen retains less than 0.001% of target mass. On ZK the sequence is 86.907%, 86.907%, 86.907% and 82.594%. These thresholds summarize a continuous rule after development. They are neither independent calibration estimates nor decision thresholds for the reserved outcomes.

## Limits of the replay

The [Arena reader](store76.py) used a narrow latitude grid. It moved each historical corner 14 cells inward along the first coordinate, leaving relative coordinates *within* corners unchanged. The global propagation replay assumes the usual ±40 along both axes, so conflict with the assumed geometry can contribute to the poor fit there. The [Vortex development source](RUN77.md) includes repeated historical records, with the score here weighting the stored rows. Neither replay justifies a claim about independent trajectories. The new public reserve uses native 128 by 128 windows and an explicit clustered analysis. No development study enters the primary test.

The fitted spectrum can be wrong despite low uncertainty within the fitted family. A safeguard needs both a testable coverage assumption and an explicit definition of improvement relative to an available fallback. A high reported dimension from a low-rank sample covariance alone provides neither.
