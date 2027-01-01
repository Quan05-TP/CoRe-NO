# H355–358 · Prediction receipts, arrival estimation and unseen-medium transfer

[Pre-data reservation](RESERVE346.md) · [Known-medium plan](RECORD354.md) · [Costs](probes354/budget.csv) · [Validation](probes354/dev.csv) · [Prediction ledger](probes355/predictions.csv) · [Arrival pilot](probes356/migration.csv) · [Inputs](probes357/ledger.csv) · [Training](transfer358.py)

**Before final evaluation.** The H354/H355 primary remains Adaptive even though its three-medium development average is slightly worse than Global in equal updates and Soft in equal time. All 160 checkpoints were reloaded on the cluster. The 480 validation means matched their recorded values. The largest relative discrepancy for the first sample in a batch versus processing it alone was 0.000160. Predictions on the public 500 line images and 50 digits per medium are fixed by [H355](probes355/sealed.json). No final target scores have been viewed.

For H358 the primary is **Joint**. Fix this candidate before seeing any transfer training outcome. Leave out one medium at a time. A held-out operator, its training data, speed map, normalization statistics and validation loss cannot enter training, model selection or prediction for its fold. Each model learns on readings and images of the other two media. Use only the two included media for checkpoint validation. Compare all three held media. All requests, including shifted digits, are processed independently. The operator split is enforced per fold. We already know development statistics for all three media from the preceding studies, so the benchmark itself is no longer unseen by the researchers. This is an algorithmic leave-one-medium-out experiment. It does not certify a novel PDE, a never-studied benchmark or zero-shot generalization to some arbitrary wave dynamics.

## Testable hypothesis

A second Carbon High review proposed subaperture migration, time dilation and angular evidence from recorded wavefronts. The implementation uses a simplified global scale and an independently chosen focus objective. It does not use the suggested nonlinear speed inversion, local lens optimization or synthetic augmentation. No speed estimates from the test medium enter this method. No claim of calibrated subsurface speed or uniqueness follows from the transform.

Learn dense response matrices on each training medium as in H348. At each spatial coordinate and sensor, find the peak of the analytic-signal amplitude computed along time. Refine that frame by parabolic interpolation. Exclude implausible times in a geometric mask, smooth the remaining times per cell with amplitude weighting, and shrink to the training-medium's mean frames per grid cell. Form a reference table by averaging the two fitted and two straight-path estimates. H356's diagnostic registers each recording to just one other medium. Its effect on the mean absolute signed-migration cosine is mixed (.293 to .304 for the lens, .332 to .325 and .268 to .258 for the others), so retain a no-registration control.

The main transform operates independently on each recording. Compute analytic phase quadratures and amplitude. On 32×32 locations and 32 sensors, sweep 21 time dilations from .65 to 1.4. Form eight contiguous groups, average within each, and compute the mean squared amplitude across those groups per location, separately for the in-phase and smoothed envelope paths. For each, compute log mean squared power minus 1.55 times log mean power with stabilizers. Weight the envelope by .45, subtract .28 times squared log dilation in units of .35, multiply the scores by six, then take the softmax-weighted mean dilation and clip to [.78,1.24]. Upsample evidence by time sampling at the native 128 sensors and 64² locations. Keep eight directional averages for each signal. This is a heuristic registration. It cannot determine speed and depth uniquely from every source.

|Method|Inputs in addition to normalized history and two coordinates|Decoder|
|---|---|---|
|Raw|Replicated unregistered traces|U-Net|
|Fixed|Reference paths without registration|U-Net|
|Scaled|Individually time-scaled reference|U-Net|
|Shuffle|Same scale, fixed sensor permutation for the signed migration|U-Net|
|Bank|In-phase and quadrature migrations from the two source media|U-Net|
|Joint|In-phase and quadrature for fixed, scaled and averaged source migrations|U-Net|
|Envelope|Two migrations with envelope statistics only in the added features|U-Net|
|Neural|Joint|Local residual network|
|Fourier|Joint|FNO|
|RawFNO|Replicated unregistered traces|FNO|

All methods get the same complete pressure history with RMS normalization of each request. The raw channels include that history, the imaginary quadrature, the envelope and a rectified onset. Values are cached in binary16 and converted to float32 at training. Every model consumes 66 channels on the 64² grid. Methods using fewer distinct channels repeat them to keep decoder capacity matched within a backbone. Since Shuffle has fewer distinct channels than Scaled, it is a negative control, not a precise estimate of the isolated effect of a permutation. Preserve that limitation. The transfer training features use training data for both delay fitting and learning. Unlike H354, no out-of-fold training inverse is provided. There is no training-label lookup at inference.

Eight seeds per method, 4,096 updates and 44 seconds of synchronized optimization, four validation checks for each budget, blocks of eight, batch size 24, AdamW with initial and constant learning rate .001. Use the same paired sampling order and the average relative squared loss. Minimize the mean validation relative norm across both training media. Timing excludes validation, initial setup, common data processing and inference, all reported separately where measured. Raw data arms can be cheaper if deployed independently. Include zero and source-bank regularized inverse controls at their own costs. Report results by the same criteria as H354 and use the same test-source order. Save predictions for all folds before opening final labels. H356–357 and H358 use the same eight-shard interface as H347 with output directories arrival356a, migration357a, transfer358a.
