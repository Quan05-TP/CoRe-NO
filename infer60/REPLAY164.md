# H164 · Retaining phase over large gaps

[After-test diagnosis](REPLAY163.md) · [Estimator](state164.py) · [Replay](test164.py) · [Mean scores](probes164/averages.csv) · [All fittings](probes164/modes.csv) · [Slots](probes164/panels.csv)

This is a retrospective redesign on the opened [H162](RUN162.md) panels. We were influenced by the observed Fourier support, true dynamics and generator family. The score does not replace the locked failure. No response, exact timestamp or generator name is given to a prediction function.

Use a periodic plane-wave expansion with square spatial supports of half-width 3, 4, 5, 6, 7 or 9. Estimate a common offset and complex amplitudes of the **field**. Preserve phases between the four distant exterior windows. Fit velocities from a single step using spatial derivatives in the exterior squares. Unlike five-step inference this can still give a useful initial direction when the same pattern has translated by more than a local window between historical packets. Optimize velocity and attenuation by variable projection, with ten initializations or model structures per bandwidth, 12 iterations on the first four windows plus four iterative updates on all windows. These include no damping, second-order damping, axial quartic or radial quartic damping with combinations of zero and nonzero motion. Held-out time fit and all-history fit have different purposes. Scan possible elapsed times from 25 to 109. The 33 current pairs and nine earlier pilots resolve a mixture over this latent time. Use the same clock for the 16 hidden locations and take the difference implied by the fitted multiplier.

The nine pilot differences are held out of an auxiliary clock scan when calculating a diagnostic. Final prediction and choice of model both use their observed values. Each spectral candidate is clipped at six times a signal scale computed from paid changes. A gate uses the current and held time discrepancies, level agreement, fit and response dispersion. The method makes no reading of other requests. A fixed-size check replaced all later requests by heavily altered ones. The first output and diagnostics stayed within the prespecified numerical tolerance. In a preliminary comparison which also changed batch and request sizes, a candidate changed by $1.18\times10^{-6}$ and a diagnostic by .00241. Floating point sensitivity to batching must be disclosed. The identical-batch corruption test isolates information sharing. The initial guess is unchanged by corrupting the last window.

| Panel, gap 14 | Previous attention transfer | With phase-retaining update | Update alone | Weight above .5 |
|---|---:|---:|---:|---:|
| Transport | .725654 | .0000099 | .0000099 | 300/300 |
| Mixed | .399210 | .0000055 | .0000055 | 300/300 |
| Viscous | .991945 | .991945 | 2.288637 | 0/300 |
| High | .653651 | .455068 | .021263 | 80/300 |
| Fisher | .941527 | .941527 | 2.819986 | 0/300 |
| Gray | 1.003374 | 1.003374 | 1.101072 | 0/300 |
| Kolmogorov | .992121 | .992121 | 1.050502 | 0/300 |
| Chaotic | 1.001147 | 1.001147 | 1.030193 | 0/300 |
| Mean | .838579 | .673150 | 1.038959 | 680/2400 |

Using Lens160 as the fallback gives a mean of .708888, down from .906107. The gain in the first two panels does not require an especially strong fitting reference. Sign reversal scores about 2.0 there. Average inferred velocities are close to (5.25, 5.25) and (2, 2), respectively. The field fit also recovers a coefficient near .25 on High, but is sensitive to extrapolating the near geometry at gap 4. There the update alone scores .32739, far worse than the attention estimate .07484, and essentially no update is applied.

No improvement is demonstrated for the five nonlinear examples. The cause of the large improvement for the linear examples may be a highly specific match between the basis and the data source. An independent experiment must also expose strong competitors to the same prior. The earlier negative transfer and the better score from an equivalent solver attached to a competing reader both matter.

Archive SHA-256 `08c92ae0ae109c1d044ca238343f81251b58be625d15e3cac6c89fba5ad4f00a`.
