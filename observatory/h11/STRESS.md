# H11 synthetic stress tests

Run from `research423` with `python -B -m observatory.h11.stress ../work/h11_stress --device cuda` and `python -B -m unittest observatory.h11.test_stress`. The first command writes seed-level `stress.csv` and aggregate `stress.json`. CPU replay is supported. GPU and CPU arithmetic and random batch sequences may differ.

This exploratory experiment generates its own train, calibration and evaluation waves. It reads no data files or model checkpoints. The numbers below use **separately fitted synthetic weights** on a laptop RTX 4060, PyTorch 2.6.0 and NumPy 1.26.4. They provide no estimate of the locked H11 benchmark scores.

## Design

Each base wave is a sum of eight cosines with independent directions and phases, wavenumber magnitudes uniform in [0.2,1.45], Gaussian coefficients normalized to Euclidean length √2 and angular frequency 0.75 times wavenumber magnitude. This solves the continuous free-space scalar wave equation. Frames 0–4 are observed. The target is the signed change from frame 5 to 6 in the central 4×4 cells.

Use 384 generated training objects on six H11 layouts, 48 new objects for thresholds and 192 new paired queries. Use seeds 8111, 8112, 8113 respectively, with 8114 for faults. Use H11 Active acquisition on clean histories before introducing station faults. The double-speed control recomputes acquisition from its own readings. The fixed-policy fallback for flat pilot histories never triggers. Fit full Reader with the shared objective, normalized SpectralProbe prior, AdamW at 0.002 with weight decay 0.0005, 128 batches of 32, seeds 0–2. Use final weights and support fallback. This probe omits formal checkpoint selection, timer and interval calibration.

Support uses the existing five-neighbor diagnostic and layout-specific rank 44 of 48. For comparison, threshold the held-out final increment mismatch at rank 44 of 48 Active examples pooled across layouts. This second threshold is diagnostic only. The actual reader uses mismatch continuously. The prefix check is conditional on a fixed selected layout. The pilot policy itself observes five frames.

## Results

Averages over three network initializations on shared trajectories. Rates are percentages above threshold. AUC ranks a case against all clean scores, counting ties as half. Error is mean per-object center change RMSE in generated units. The clean row gives empirical false alarms. Layout-dependent selection and small calibration samples can yield rates away from 10%.

|Case|Support %|Probe %|Support AUC|Probe AUC|Error|
|---|---:|---:|---:|---:|---:|
|Clean|20.3|8.2|.500|.500|.628|
|Hidden +|20.3|8.2|.500|.500|.843|
|Hidden −|20.3|8.2|.500|.500|.867|
|Reverse last increment|100|100|.955|.999|.628|
|Noise 0.025|20.3|7.6|.503|.499|.628|
|Noise 0.10|20.3|7.3|.513|.517|.628|
|Noise 0.25|24.5|10.4|.575|.617|.629|
|Noise 0.50|84.4|26.0|.890|.785|.629|
|Noise 1|100|58.5|.967|.912|.628|
|Noise 2|100|84.2|.994|.955|.629|
|Noise 4|100|95.7|.997|.965|.648|
|Double speed|92.2|81.4|.939|.933|1.127|

Noise affects only frame 4, in one shared random direction per object with RMS equal to the stated multiplier of the original 75-reading RMS. Reversal replaces the last reading vector by twice the penultimate vector minus the last one. Strong detection of these faults coexists with nearly unchanged error. Mismatch normalizes by last-increment power plus a floor, limiting separation at high noise. The two detectors have unequal clean alarm rates. AUC and rates describe different aspects of performance.

## An invisible family

For 512 cosine waves of the same speed and frequency range (seed 379), form the measurement matrix A for all five frames at the union of 39 sites and the center change matrix D. The 195×512 A has smallest reported singular value 0.00110. For an orthonormal basis N of its null space, take the leading right singular vector v of DN. Scale Nv to produce a center change h with RMS 0.6. The maximum exterior discrepancy of this perturbation is 5.42×10⁻¹⁶ or less. Its field RMS over the seven sampled grids is 0.266. Adding or subtracting it preserves the equation and all potential pilot and follow-up readings. The perturbation enlarges the generator beyond eight components. This is a constructed ambiguity, with no assumption about its incidence in real datasets.

After checking the numerical residual, reuse exact clean inputs for both signs. For any common prediction with clean error vector e, the mean of the two squared RMS errors equals RMS(e)² + 0.36. Their average RMS error is at least 0.6 by the triangle inequality. Identical histories imply identical diagnostic scores for either sign, even if the policy adapts within this menu. Both diagnostics stay quiet on 75.0% of these examples. Resolving the ambiguity requires additional restrictions or measurements sensitive to the null direction. This bound concerns the constructed family and does not establish a typical-case error floor. The exported quiet_high_error is the joint fraction with neither alarm and error at least 0.6.
