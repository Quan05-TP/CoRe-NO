# H375 · Frozen thermal predictions

[Decision design](RECORD375.md) · [Scoring protocol](RECORD376.md) · [32 prediction checksums](probes375/ledger.csv) · [Seal](probes375/sealed.json)

All predictions for all nine decisions, 1,200 trials and four configurations were written on the cluster before reading reference temperature arrays and author fit/score tables. Each contains all 24+96+96 time steps at all 216 grid points. The estimator reads driving series, geometry, time, stated noise, sensor positions and calibration readings only. A scoring program is included with this lock. Corrections for file formats, if needed, must preserve the prediction hashes, metric, cohorts and selection rules.

* Prediction seal SHA-256 `fccb3e44ea3b06e10cbd907569363a2ffdc7be225fabeeb3f83e5389f57c8b7d`.
* Aggregate zip SHA-256 `76545a851ae273ced1608d24732c9587d9312cb0b7e24fa4c6866e5d08a3dde7`.
* Maximum basis error 7.05 × 10⁻⁸ K. Minimum branch effective sample size about 3.76 out of 2,048, so convergence of the integration is an open empirical question. Check branch relevance as well as low effective sample size.
* Single-worker elapsed times 54.1–105.75 s across the eight A800 slots, including saving prediction files and diagnostics. The implementation times the component operations separately in the ledger. No reference arrays, original sensor observations or predicted temperature fields are uploaded here.
