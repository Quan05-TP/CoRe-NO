# H268 · Commitment for two new sources, before scoring

[Sample reservation](RESERVE239.md) · [Observation audit](probes240/census.csv) · [Input overlaps](probes240/repeats.csv) · [Development history](RUN263.md) · [Matched costs](probes264/timing.csv) · [Direct network costs](probes265/timing.csv) · [Predictions](probes268/sealed.json)

All predictions for the following comparisons are immutable. No H240 response has informed model or baseline choice. Extraction creates the hidden responses. Checksum verification on the corresponding files is part of preparation. Scoring will open them only after this decision has been published. The prior failure in [H235](RUN238.md) remains in the record.

## Primary and controls

**Modes** from H264 is primary on both clocks. It was selected on the H246 development shards after a substantial search. It takes cosine coefficient $j$ of each of 116 bounded proposals $v_i$. With learned shared score $b_i$, mode score $a_{ij}$, and validity mask $m_i$, its estimate is

$$\hat y_j=\sum_i \frac{m_i\exp(b_i+a_{ij})}{\sum_l m_l\exp(b_l+a_{lj})} v_{ij}.$$

One explicit null column permits shrinkage. The logits use the full standardized history, a separate single packet, shared moments and individual inverse diagnostics. A coordinate can select a different proposal from the next coordinate. The output need not satisfy any single PDE. Its innovation claim must therefore depend on what its observation-derived proposals and individual mode decisions contribute. A softmax by itself is not novel. No equation identifier, recording index, other request or known elapsed gap is supplied. The subtask is reconstruction of an unobserved increment in an independent record. It differs from both future rollout and recovering a complete field.

Each of the ten H264 rules sees all the same inputs and targets. The backbone, initial state for each seed, training-index stream, optimizer, candidate computations and 442,994 nominal parameters are identical. Different losses use different degrees of freedom. Their measured costs include different forward and backward operations. The fixed-step clock is 2,048 updates of 128 requests. The fixed-time clock is 34 seconds of optimization, synchronized every eight steps, with a maximum observed cost of 34.211 s. The reported time excludes validation and checkpoint copies. A separate wall column includes those costs. Six checkpoints are eligible equally for all methods. Fit all eight seeds for both clocks. Never choose a seed or average predictions across seeds for the primary. Report the average of the errors across seeds.

| H264 rule | Development, fixed | Development, time |
|---|---:|---:|
| Modes | .857996 | .859565 |
| Evidence | .860506 | .860889 |
| Robust | .860419 | .861337 |
| Simplex | .861490 | .861949 |
| Bridge | .862545 | .863809 |
| Resolvent | .863819 | .863807 |
| Polar | .863722 | .863633 |
| Vector | .870884 | .869916 |
| Rank | .872827 | .873232 |
| Quantile | .873683 | .873619 |

H265 independently trains four direct architectures using the complete recordings, direct statistical features and the same signal scale. One has a coordinate trunk, one attention over 20 patches, one operates over three layers of Fourier modes on a subpixel packing, and one learns a conditional linear filter. These are purpose-built adaptations. Their best development mean was .983975 at fixed steps and .984481 at fixed time. They use the same H246 records, stream, optimizer, timing and six validation chances. They differ in capacity and have no need for the online inverse bank. These are training-budget comparisons only. Separate all solver and inference costs. The H264 comparisons provide the most direct compute control.

H266 restores the 75 H233 policies with the corrected bank. It also reports 361 analytic or proposal outputs with no neural postprocessor, including the original 233, with H252 replacing two branches. Keep the original 94 superseded outputs solely as a check of numerical sensitivity. H267 adds 26 direct physics predictions without fitting any new trainable reader. H241 contributes 341 earlier controls including Trace, H53, physical, kernel and complete-history architectures. Those methods have different development data, assumptions and costs. The count of output columns includes numerical variants, nulls, tied outputs and sign controls. It is not the number of independent trained models.

The H268 record includes 14 additional post-fit diagnostics. Dropping a family removes its local proposals from selection and pooling. It leaves the common global statistics intact, so this is **not** retraining without the family. NoRaw removes the standardized raw path only. NoGlobal and NoLocal similarly remove an input path, Tied averages the fitted weights across modes, Flat averages the valid proposals, and Opposite reverses the primary. Keep them as diagnostics. All named H264 competitors other than Modes, all H265, H241, 75 H233 rules, 361 corrected controls and 26 H267 outputs are eligible. Also give an expanded comparison including all diagnostics. Evaluate both one fixed rival across equations and the lower error of all eligible rivals chosen separately per equation. A benefit against only the direct or earlier methods cannot qualify as comprehensive superiority.

## PhysBiasBench and forced-flow scoring

Compute each per-request RMS after separately centering the actual and predicted 16-dimensional change. Sum errors for both requests across the 50 rows in each IC group at one stride and divide by the sum of actual centered RMS on the same rows. Retain records with zero responses in the numerator. Never assign a finite ratio to a group with zero denominator. For those groups show the absolute error, explicitly flag the ratio and average over defined groups within the stride. Weight defined strides equally within an equation and weight the eight equations equally. Report the pooled 250-row alternative as a sensitivity analysis. Small denominators remain, even if their ratios dominate the result. For the full increment, use the same H241 predicted level for every column. A supplementary own-level diagnostic can only be interpreted as such where a model supplies a level. Validate by a separate orthonormal rotation and CPU sample checks.

Report separately the two panels of the other release. Forced uses its final 200 trajectories, Extra the other 1,000, under exactly the same observation experiment. This is 3,200 distinct input trajectories, 11,200 trajectory conditions with repeated strides and 22,400 requests combined. There are 25 identical paired inputs for which the two requests coincide in the first release. Keep all and cluster. Report simulation records from the three final shards separately from the releases and from model selection.

Bootstrap 10,000 times with replacement. Couple draws within each source across methods, repeated strides and requests. For PhysBiasBench resample one 50-vector of ordinals shared across all equations and ICs. Resample the eight training seeds jointly for all comparisons. Resample the 200 and 1,000 groups separately. In each draw recompute ratios and reselect the lowest-error eligible competitor at the comparison level. Also compare to the best fixed single competitor and the separately chosen per-equation envelope, and to the nine H264 alternatives alone. Positive advantage means competitor error minus primary error. Give 95% percentile bounds and a Bonferroni sensitivity interval over the eight equations plus Forced and both clocks (18 comparisons). For both eight-equation means and the two Forced clock results give an additional joint interval over four. Bootstrap selection is a descriptive stress test near ties, not an exact finite-sample test of superiority. To claim stable broad leadership require directionally favorable results on each system at both budgets, supported by the adjusted intervals against the eligible set. No claim based on average alone. Extra and the simulation check are supplementary.

## Recoverability

The calibration set has 192 trajectories in each of eight simulation groups. Estimate the ratio of realized Euclidean error to each observation-only scale. Use the maximum of the two scores on a trajectory and the order statistic at $\lceil .90(n+1)\rceil$. Report the pooled rule and the maximum across simulator-specific quantiles. Main assessment uses the pooled residual radius for Modes. Compare exterior scale, early-history scale, dispersion, signal and constant radii. A prediction with norm above twice its own calibrated upper error radius is declared useful relative to zero. On the event that the radius really covers the error, the triangle inequality guarantees strict improvement. Evaluate coverage, acceptance and errors on accepted requests. A coverage statement under exchangeability is marginal, not conditional on this selection event. There is no coverage guarantee on a new dynamics distribution. Test this empirically without recalibrating on the reserve.

## Reproduction

Run the phases behind H241 and H242 first. In the same campaign root run the modules below with slots 0 through 7 on separate GPUs, then summary as in [the earlier analysis](RUN263.md). The H266 and H267 slots wait for corresponding H265 completion. Capture the logs by slot. The H268 files contain predictions for 42 public panels and one simulation group for 16 clock and seed pairs. A sampled request reordering check across runs had maximum normalized discrepancy below $1.4\times10^{-7}$.

| Module | Directory | SHA-256 of the inventory or seal |
|---|---|---|
| prepare240 | release240a | `1b8749a85e1a987e8064365356717d92a6b75a32b635df8158c447c065a20323` |
| control241 | control241a | `aa4aaddec8c9a9f4492d19b8d98db52c4acfc2aa40f6b2bd711504e3804fa201` |
| predict242 | pred242a | `61496f0f9f1037f59adc1c252cda925d428fa226223b45664428c8909a0388e1` |
| budget264 | fit264a | `d9f4a49b07e226fa8d1803b191916f89a2672d0b7c32c0917ceb41ac68978eb2` |
| budget265 | direct265a | `ed35540dd80a73e114b74d79a4fa169c8b5fa8f5fa04b3a7cead89ab178dd912` |
| compare266 | compare266a | `75546d4cf12e4bb45a387af05c5b8f602cafd5bb09aa385b268e30ee1a5755a0` |
| bank267 | bank267a | `71e3255e29148ae90f0757c116490c90fd43307ce5ebd78dd5743c6e5f5348ed` |
| predict268 | pred268a | `4624998cfc77788734c0b3a98289a86d51b618dd1a6aa7f9262799f63132aa67` |

### Archive receipts

- H242 `469de88ef6b3957b6e0f0e676236235eef20c02939ed95ba53a763c631615aa3`
- H264 `7a04db16efafffc724e93b4be3daa975c27ab67d7c6c20a62ed06ade3fe22f1e`
- H265 `ae63b00d27c76a42dab02343b120a8446e8c427056b7b922abc57463dc50d5b9`
- H266 `a414ea206a49b3d3254f5d4b078e13f743b67c45a76e259c6ae237949cb28d7e`
- H267 `ab7010699ccc42149571fce1f769ce390267beb7c407eaddba73ec811ef34f45`
- H268 `efc9d161feaae6747911408e2dfbf4c5fc89f90deecb60defcaf606569d412fd`
