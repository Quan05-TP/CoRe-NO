# Spatial holdouts, identifiability and the compute audit

These development experiments use the [Atlas views](../atlas/PUBLIC.md) of HX, LDC, Lake, PO and AR. They do not read test labels. Lake is retrospective and the PO development cache used here has only 1,752 train and 209 validation objects. These are adapted tasks, not official leaderboard scores. In particular, HX and LDC use peripheral development points. The held-out central test region is not evaluated.

From the repository root, install NumPy and SciPy. Use fresh output paths outside the checkout. DATA contains the task directories and PO_ROOT contains the PO directory. The split and scoring code expects the Atlas NPZ schema.

~~~sh
python -B -m unittest discover -s fieldcv -t .
python -B -m fieldcv.space_run --root DATA --po-root PO_ROOT --out MAIN
python -B -m fieldcv.space_controls --root DATA --po-root PO_ROOT --out CONTROLS
python -B -m fieldcv.space_summary MAIN CONTROLS --out paired.csv
python -B -m fieldcv.space_budget --root DATA --po-root PO_ROOT --out BUDGET
python -B -m fieldcv.space_summary BUDGET --out budget.csv
~~~

Each runner records a plan, code hashes, a JSONL score stream and a completion marker. You can shard MAIN and CONTROLS with disjoint --tasks or --seeds and pass all directories to the summary command. The summary rejects incomplete runs, modified code, duplicate or unpaired arms, inconsistent mask metadata, changes to the replicated group scores and over-budget rows. Preserve the data cache separately. The code hashes do not identify the upstream files.

## Design

- Use 16 and 48 distinct reference groups, also distinct entities when available. Rotate ten joint reference and mask draws. K is the revealed wall pressure count, 0 or 16 for AR and 0 elsewhere. All arms receive the same allowed features. No output at any target location enters the fit. Hidden pressure values are masked. Validation outcomes have influenced model development.
- Scatter removes roughly one third of aligned HX/LDC sites by quadrant, a stratified set of cells in a 6 by 6 mesh for PO/AR, or one of each three depth bands for Lake. Block removes an axis-aligned half or the deep half for Lake. Enforce distance above 1e-6 from every visible reference label. Remove empty rows and renormalize area weights. The block design has at most four masks for a planar system.
- Compute RMSE after scaling channels by training standard deviations for reporting only. Average object losses within group, then across groups. Report 100 times one minus the ratio of mean losses. Positive gains favor the proposed arm. Bootstrap intervals resample paired draws 10,000 times. They describe draw variability conditional on the validation pool. They do not account for multiple comparisons or transfer to new populations.

## Model and controls

The common dictionary crosses object kernels with 12 spatial kriging models. Coordinates include raw, boundary-stretched, edge-distance and boundary-layer maps. Each map uses an exponential, Matérn 3/2 or Gaussian kernel. The constant trend is unpenalized. Candidate calibration uses object PRESS plus omitted-site PRESS for aligned grids. On nonmatching meshes it leaves objects out, using up to 18 visible points per object for calibration and local ridge features. The kriging fits retain all visible labels. The ridge bank includes location-dependent external averages and scale differences, with three penalties. Its basis uses only support inputs. For a weather sequence, the input coordinates are time features, without a spatial boundary interpretation.

The mean kriging variance over scales defines a geometry score. Map the reference score's 20th and 80th percentiles to 0 and 1 and clip outside. At zero spread use 0.5. With gate g, fit two convex mixtures with weights proportional to 1.2−g and 0.2+g. Each uses an initial fit and one reweighting by inverse smoothed object RMSE. Blend the predictions using the query score. No task identifier or validation error selects the scale.

- **adaptive** uses four 80-step solves. **external320** fits one 320-step mixture on the same predictions. **object320** uses four 80-step solves with object reweighting alone. **geometry320** uses the geometry gate and two 160-step solves without object reweighting.
- **global** and **channel** select one tensor-product predictor globally or per channel. **stack** and **stack320** mix tensor-product predictors. **pooled320** adds precision pooling. **prior_stack320** replays the earlier wider object bank with local interpolation and the spatial mean on identical masks. **prior_split**, **separate**, **resolved**, **support** and **contrast** are additional mechanism checks.
- **regime** is a follow-up on HX and LDC with fresh seeds. It fits the geometry-only mixture with two 32-step solves. **long** fits one 1,280-step mixture. Run three randomly ordered timing rounds and charge each arm the full shared cost plus its median exclusive time. For the main experiments charge actual exclusive time once. All fits use one CPU thread per process and a common 60 s post-run cap. Loading, masking, scoring and the separate witness calculation are excluded. Identical step counts do not imply identical arithmetic or runtime.

## Identifiability

For one reference layout, a noiseless Gaussian RKHS of unit radius and zero measurements, the power function gives the maximum magnitude attainable at an unseen point. The normalized residual of the query kernel section after projection onto the sampled sections gives two opposite witnesses. The runner records numerical error, scale, rank and half-gap. These are conditional scalar examples. They do not establish that two physical PDE solutions satisfy the same drivers or boundary conditions. The empirical error ranking uses the 12-model kriging variance, a separate diagnostic.

## Findings on the local development views

Across 24 conditions the primary model improved 19 mean scores over external320, 12 over object320, and 15 over prior_stack320. It led all eight kernel controls in only six conditions, four of them HX. The eight controls are global, channel, stack, stack320, pooled320, external320, prior_stack320 and object320. This per-condition comparison is retrospective. It does not define a deployable selector.

In the fresh-draw compute audit, HX scatter improved about 3.5% over long at both sample budgets with eight wins out of ten each. HX block won twice out of ten at each budget and the draw intervals included zero. All four LDC intervals against long included zero. The same validation objects recur. These observations do not establish a universal operator or zero-shot transfer across physics.
