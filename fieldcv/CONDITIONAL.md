# What can one interior observation identify?

This is a development study on five local Atlas views. It reuses the [contiguous block protocol](BLOCKS.md). No official test labels enter this experiment. The data views describe a block reconstruction problem, with no claim of resolution transfer on a new solver mesh.

## Reproduction

Use the repository root, Python, NumPy and SciPy. DATA contains HX, LDC, AR and Lake, and PO_ROOT contains PO. Both directories hold the compiled train and validation views. Use a new output directory.

~~~sh
python -B -m unittest discover -s fieldcv -t .
python -B -m fieldcv.conditional_suite --root DATA --po-root PO_ROOT --out NEW_OUTPUT
~~~

The suite runs the analytical control, physical pair audits, all four historical runners, the one-sensor controls, and identified_run with and without a sensor. For parallel runs split each runner by disjoint task and seed sets. Supply all shards for each group to conditional_summary via --history, --controls and --runs. Source digests, time caps, masks, group means and paired coverage are checked. The single-process suite runs the same components sequentially. Set FIELDCV_ROOT and FIELDCV_PO_ROOT to enable the real-data tests.

## Two distinct questions

* physical_pairs uses only training objects from different groups and entities. Hold out normalized y >= 0.5. Shortlist the union of four nearest external signatures per object and up to 4096 random controls. Recompute full driving distances including any pressure stations. Require mutual spatial matches within 0.025, at least half coverage on each side, and compatible external geometry. The primary definition uses external and visible standardized RMS at most 0.25 and hidden RMS at least max(1, random registered 90th percentile). Fewer than 30 registered controls means no calibrated threshold. This is a sampled search. No selected IDs or hidden differences go into fitting.
* sparse_pairs replaces the visible comparison by one independently selected point per object near the cut with a center tie-break. airfoil_audit checks the channel contributions, frame, scale and registration radius. These are post hoc sensitivity checks. In the prediction benchmark masks vary across seeds and sensor ties follow anchor_panel's lexicographic rule.
* shadow_source constructs two solutions with the same boundary values, fluxes and lower half. Their hidden compact source terms differ. A sensor inside the perturbation separates this pair. A sensor outside cannot. The two-point minimax bound only applies to this unknown-source construction.

## Estimator and comparisons

External responses include spatial layer potentials and gradients or two-sided sequence memories. Where the inputs encode a square mixed boundary trace, a regularized harmonic collocation candidate is available equally to the kernel and response fits. It contains no interior source. This prior assumes the boundary token convention in atlas/public_olbc.py. The fits are repeated separately on each system using the same algorithm.

Form a bank of kriging, driver and local regression predictors. Estimate per-channel simplex weights with four 80-step rounds of object reweighting. The response fit adds differences of predictions between reference objects close in external features and location. Pair weights decrease with standardized response differences. The matched kernel uses zero contrast weight and runs the same tensor operations. This discount is a heuristic for robustness. It can suppress a physically important sharp response. No causal effect or identifiability theorem follows from these pairs.

For one point just outside the missing block, predict it jointly with all queries. Propagate its innovation through support residual covariance modes with eigenvalue shrinkage and a distance-decaying correction. Saturate the input to the modal correction at 2.5 residual scales and retain the direct component. One location includes all output channels. The zero-sensor fit with identical eligible objects is included in the one-sensor controls. Always compare arms within one panel. Objects without an outside reading are excluded from that panel, particularly in HX and LDC.

Aligned reference layouts omit a site across objects for spatial calibration. Other layouts omit an object and can retain coincident locations in other objects. The mixture uses the same reference responses for weight fitting and residual estimation. The residuals therefore lack full nested cross-fitting. Full training SD is used only in reporting. The loss averages per-object normalized RMSE within validation groups and then equally across groups.

## Interpreting the CSV files

D and R reuse 10 and 8 prior development seeds. The pooled file all has 22 conditions per sensor budget. X_full repeats PO alone with 12 additional seeds after inspecting D and R. X is a secondary diagnostic against the common kernel bank. All reuse validation objects. The initial conditional_run prototype is retained for diagnosis, outside the primary results.

* matched compares the same bank, update, single CPU thread and 320 optimization steps. The 60-second ceiling applies per estimator per case. Legacy controls differ in actual work. Shared preparation is charged to every method, including shared computations for the different update variants.
* best takes the lowest average loss per condition among 21 historical entries plus the common kernel at zero sensors, or 8 kernel updates plus 8 historical fits times 4 residual rules at one sensor. Some entries are duplicates. This retrospective envelope cannot be deployed directly. bank restricts this comparison to the common kernel family. Positive gain is 100 times one minus the ratio of mean losses.
* reselect_lo and reselect_hi repeat the control selection in 10,000 paired seed bootstrap draws. Ordinary best intervals keep the selected control fixed. Axis-specific gains hold the across-direction control fixed. No interval corrects for multiple comparisons, adaptive development, or shared validation objects.

In the pooled local run, zero and one sensor led the respective envelopes in 3 and 7 conditions out of 22. Only PO half-domain conditions had positive lower bootstrap endpoints. The matched comparison alone gave 16 and 18 wins. This gap is a reason to retain the legacy controls. For the selected PO half with complementary sampling and one sensor, the simpler response_stationary update improved on response_bounded. The evidence does not establish a cross-system advantage.

| PO half-domain, complementary design | Draws | Model RMSE | Lowest control RMSE | Relative gain | Paired 95% interval with reselection |
|---|---:|---:|---:|---:|---:|
| No sensor | 18 | 0.3750 | 0.4013 | 6.55% | 1.17 to 12.49% |
| One sensor | 18 | 0.3057 | 0.3388 | 9.77% | 4.22 to 14.79% |
| No sensor, additional draws | 12 | 0.3506 | 0.3578 | 2.01% | -0.96 to 5.13% |
| One sensor, additional draws | 12 | 0.2960 | 0.3117 | 5.02% | 0.97 to 8.50% |
