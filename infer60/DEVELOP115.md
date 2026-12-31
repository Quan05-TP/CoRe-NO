# H115 · Does weak directional evidence justify switching off a prediction?

[Decomposition](DEVELOP114.md) · [Rule](response115.py) · [Opened tests](dev115.py) · [Aggregate errors](probes115/macro.csv) · [All 5,760 evaluations](probes115/develop.csv) · [External diagnostics](probes115/exterior.csv)

A proposed local correction uses four historical corners and the current packet to estimate a response slope per spatial subspace and exterior predictor. Each history window is weighted by its measured exposure and packet similarity. The squared projection moments use a smoothed reciprocal RMS weight to emphasize directions with an effect on the sum of errors. This is a surrogate objective. Deleting a block of five moment rows estimates variability of the regression coefficient. The underlying cross-fitted predictors share support, so the four deletions do not supply independent coverage guarantees. The table uses the H106 inference bank and Chart81 time-clock replicates on the old studies.

| Rule | Far | Near |
|---|---:|---:|
| H106 original | .733011 | .364462 |
| Directional fit and transfer penalty | .741509 | .364650 |
| Fit without caution | .733428 | .365452 |
| Damping alone | .739847 | .362015 |

The long-gap penalty attenuates a useful fallback on Arena, changing its error from .8594 to .9512. The fit reduces the errors on Thermal from 1.0115 to .9995 and Drop from 1.0380 to 1.0081. Zero change scores 1 by definition. **No improved far-gap method emerged from this family.** A weak correlation among local responses cannot distinguish a legitimate low-frequency extrapolation from one with an incorrect sign. The near improvement with damping alone is a development observation. No method was applied to any new public reserve. Raw records remain on the cluster. Summary archive SHA-256 `fc030e55262aed192e884818854d76afcd08367c70d74e5a82b9cfb68bd41d95`.
