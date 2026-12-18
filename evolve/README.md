# Do exterior time series identify future interior motion?

**Only compressible CFD showed convincing evidence for both motion and field recovery.** The neural generator Wave failed on all three field comparisons. A separate analytic model that mixes damped plane waves from the observed history improved average field RMSE by 6.39% and increment RMSE by 4.51% over the best external controls. Most of that advantage came from CFD. The acoustic and convection forecasts recover a small fraction of the true motion.

The [protocol](PROTOCOL.md) and prediction code were committed in [f7a7455](https://github.com/Quan05-TP/CoRe-NO/commit/f7a7455223a220836554e1de088cdf7324f9ce21) before test scoring. The [two sealed inventories](results/matrix.json) have joint SHA-256 `893eec263c91b76605d1aca3110059f4e0faa1091deba98a4d52709c42f4d8f4`. These results use the local RTX 4060 Laptop GPU and single-thread CPU analytical controls. No A800 predictions are included in these tables.

## Primary outcome

Each system provides 64 new test trajectories, each with five frames of 15 exterior scalars. A fold excludes that system from supervised training and validation. The response covers two successive future fields in the central 10×10 patch. The [trajectory ledger](results/test_ids.csv) identifies the official acoustic test split and the two custom holdouts. Training trajectories were available for method development in all three systems. The physical systems themselves are familiar benchmarks. This is a transfer test on unseen trajectories, with limited evidence about entirely new equations.

Positive values below mean a reduction in error. The [per-system comparisons](results/time/report/Shrink/detail.csv) reselect the strongest of 11 external controls for each system and endpoint. The primary neural experiment allows four seconds of accepted CUDA training per fit. The deterministic analytic candidate Shrink uses the same observations and a fixed bank of eight laws. Its CPU computation is separate from the matched neural budgets.

| System | Shrink field RMSE | Best external field RMSE | Field gain | Change gain | Field stability |
|---|---:|---:|---:|---:|---|
| Compressible CFD pressure | 4.242892 | 5.087492, history mean | +16.60% | +13.05% | Pass |
| Acoustic scattering pressure | 0.196504 | 0.197600, harmonic | +0.55% | +0.33% | Fail |
| Rayleigh–Bénard buoyancy | 0.042285 | 0.043148, harmonic | +2.00% | +0.15% | Fail |

The equal-weight [macro field error ratio](results/time/report/Shrink/summary.csv) is 0.9361, with a pointwise 95% paired trajectory interval of 0.9102–0.9660. The mean core and centered shape reductions are 5.40% and 6.38%. In convection, parameter-block resampling gives a 0.9637–1.0011 field ratio interval. In acoustics the trajectory interval is 0.9792–1.0117. Only CFD passes all three stability checks. Acoustic increment error passes a pointwise comparison by a small margin, without multiple testing correction. The best external change control is DMD in CFD and a zero-change forecast in both remaining systems.

The aggregate [comparison with adaptive kernel regression](results/time/report/Shrink/fixed.csv) improves by 12.35% on field error, with gains of 28.44% in CFD, 3.75% in acoustics and 4.86% in convection. All three comparisons with that particular implementation pass the stability checks. Against a broader oracle including our own ablations, field error is 0.05% higher. The unshrunk model marginally wins CFD. Repeating the first predicted field marginally wins the other two. Choosing an oracle on test labels is solely a benchmark for comparison.

## Why motion remains difficult

The analytic candidate assigns mass to propagation speeds from the exterior trace. Slow traces receive conservative spatial variation and inter-lead change. The [order intervention](results/time/report/Shrink/fixed.csv) keeps the final observation and reverses the first four. With the measured order, CFD field RMSE is 26.96% lower and increment RMSE is 11.64% lower. The corresponding field reductions in acoustics and convection are just 0.48% and 0.58%, with intervals including no benefit. Freezing the first prediction raises joint field error in CFD. In acoustics and convection freezing slightly improves the field score.

[Post-score diagnostics](results/motion.csv) pool predicted and true increments over objects and pixels. Relative RMS describes recovered motion amplitude. Cosine measures agreement of the two increment vectors. Even a small predicted amplitude can lower RMSE when direction is weakly informative.

| System | Shrink amplitude / truth | Shrink cosine | Wave amplitude / truth | Wave cosine |
|---|---:|---:|---:|---:|
| CFD | 47.01% | 0.479 | 4.94% | 0.040 |
| Acoustic | 7.68% | 0.091 | 22.58% | 0.026 |
| Convection | 6.11% | 0.055 | 22.08% | 0.006 |

On CFD the [90th percentile field error](results/time/risk.csv) falls from 12.12 for the history mean to 9.62 for Shrink. In convection it rises from 0.07982 for harmonic continuation to 0.08027 for Shrink. Mean improvement does not guarantee smaller tail errors.

## Neural controls and budget

Wave has 81,234 parameters, identical to the order-invariant Set control. Wave's mean error is 9.62% higher than the external reference [at matched training time](results/time/report/Wave/summary.csv) and 8.48% higher [at 512 updates](results/steps/report/Wave/summary.csv). At matched time it also loses to Set by 4.29%. The model updates a damped state but the training signal does not force accurate velocity recovery under a system change. In CFD it underpredicts motion, while on the two slower systems it predicts changes almost orthogonal to the truth. Increasing step count alone has little support from these experiments.

[Actual accepted times](results/compute.csv) span 3.876–3.999 seconds per neural fit. GPU preparation, checkpointing, validation and inference are excluded. One FNO attempt briefly exceeded four seconds and its last block was discarded. The fixed-step regime gives the same ranking against external controls for the analytic method. The two regimes reuse its predictions and the same test objects. They are a sensitivity analysis. No equality of FLOPs or CPU versus GPU budgets is implied.

## Scope and next test

The motion results warrant retaining trace-conditioned propagation as a candidate. A fixed set of dispersion hypotheses and empirically chosen shrinkage constants are insufficient to claim discovery of a universal evolution law. The next prospective comparison should vary lead and sampling interval independently, include a source-trained covariance model with identical mode access, test an additional unseen family, and require improvement in increments as well as levels. Keep frozen and order-invariant controls and include changes in observation geometry. These two-time-step results cannot establish causal identification, long-term stability, or cross-resolution transfer.

The local experiment includes 240 neural fits, 48 deterministic task-method evaluations and inference-only interventions. Each of the two 552-entry matrices includes duplicate deterministic records for paired analysis. The [fixed-step statistics](results/steps/report/Shrink/detail.csv) and [neural-only comparison](results/time/neural.csv) give the other views. Use the protocol for reproduction. After scoring, run the optional diagnostics once on the completed output directory.

~~~bash
python -B -m evolve.diagnose raw out
python -B -m evolve.motion raw out
~~~
