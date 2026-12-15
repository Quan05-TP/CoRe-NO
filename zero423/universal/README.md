# Zero interior reconstruction across physical systems

A common training and selection rule is evaluated on seven splits across five systems. Fit new weights per split. The protocol does not test zero-shot transfer of a shared checkpoint between PDEs. Every target supplies zero interior measurements. Sparse labels belong only to source training and validation cases.

| Split | Target observations | Main scoring unit |
| --- | --- | --- |
| LDC, HX | External conditions | Unseen center, grouped by case |
| AR, AA, AG | Airfoil geometry, flow conditions and 16 pressure readings | Area-weighted core by case, three shifts of one dataset |
| CH | Commands and solid temperature readings | Pair of interventions on the same family |
| LK | External lake features | Profiles nested in stations, then lakes |

## Estimator and controls

1. Fit a background field without the response values and a sparse kernel regression. Fit MIMO with the available observations. For CH and airfoils also fit a direct readout, a response-aware kernel and a conditional correction to the frozen background.
2. For the correction, predict the external readings from drivers by grouped cross-fitting on source training data. Keep duplicate driver programs together. Project the unexpected part onto empirical sensor modes. A bias-free linear map of those modes depends on driver and query features. Zero innovation recovers the background in this branch. The full mixture can also use direct measurements.
3. Compute an error Gram matrix per output channel and validation group. Fit two simplex mixtures with diagonal regularization, one using only response-free experts and one using all experts. Let the response-free prediction be B, the difference between mixtures be D and the squared-error target be Y. With b equal to the group inner product of Y − B with D, use a step between zero and one proportional to mean(b) − 1.64 SE(b), divided by the mean squared norm of D plus a small risk penalty. Validation also selects checkpoints. Treat this as empirical shrinkage, with no coverage or improvement guarantee.
4. On fixed source probes, use blocked omissions of source locations to choose the extension of mean and anomaly fields separately. The extension preserves predictions at measured locations. For scattered probes the main estimate equals the risk-weighted mixture.

Compare Unified to the individual experts, simple averages and extension controls. Blind drops response experts. Shifted moves standardized residuals within a sensor bank. NoGate uses the unrestricted mixture. Augmented and Lift use airfoil-specific panel predictions with the same learned turbulent viscosity. Report them separately. Equal input access does not imply equal training cost.

## Run and audit

From the repository root, run the CPU tests and short simulator check with NumPy and PyTorch installed.

```sh
python -B -m unittest zero423.universal.test_model zero423.universal.test_response zero423.universal.test_kernel zero423.universal.test_extend zero423.universal.test_stats zero423.universal.test_blind_stats zero423.universal.test_risk
python -B -m zero423.universal.blind
```

From `zero423`, provide absolute paths. OLD must contain the archived 423 data, results manifest, scores and fitted CH checkpoints. NEW must be a separate output directory. The runner requires four A800 GPUs. It checks the archived manifest and input hashes, fits 66 networks with 5,000 optimizer steps each, records model and calibration receipts, scores historical splits and generates 32 fresh CH families before scoring frozen models again. A retry should use unchanged source files and the same output directory. Use a clean output for each new design.

```sh
python -u -m universal.run "$OLD" "$NEW"
python universal/stats.py "$ARCHIVE423" "$NEW/results.zip" --sha256 "$SHA256" --out "$TABLES"
python universal/blind_stats.py "$NEW/results.zip" --sha256 "$SHA256" --out "$TABLES"
```

Use the printed final digest for SHA256. The 423 references selected by validation and the strongest observed historical scores are separate comparisons. Historical outcomes informed development. The fresh CH primary comparison uses the standard grid, all 32 families and the original validation-selected NP. Report the other baselines and command differences as diagnostics. Grid resolutions reuse families. The 10,000 paired bootstrap replicates condition on fitted weights. The blind cohort is internally generated with the same solver. Independent evaluation on other systems is still needed.

## Additional frozen diagnostics

After the above job completes, use a separate directory for STRESS. The evaluator requires the original frozen training receipts and weights, the new CH families and the same source dependencies. The two-job cluster deployment stages the training dependencies for the first job and adds only `stress.py` and `stress_run.py` for the second.

```sh
python -u -m universal.stress_run "$OLD" "$NEW" "$STRESS"
python universal/stress_stats.py "$NEW/results.zip" "$STRESS/results.zip" --unified-sha256 "$SHA256" --sha256 "$STRESS_SHA256" --out "$TABLES"
python -B -m unittest universal.test_stress universal.test_stress_stats
```

The three airfoil shifts retain every core node. CH uses the central quarter of the domain, with no source probes there, at all three resolutions. DropCorrection and DropDirect replace one expert at a time with the frozen background. DropKernel switches to the response-free kernel. Equal averages the same predictions, with the same spatial extension. The Half intervention imputes alternating instruments with the expected reading. Noise adds one deterministic Gaussian draw scaled by 10% of the training cross-fit residual RMS. Expected imputes all readings. These perturbations leave sensor locations and weights fixed. All comparisons in this stage are exploratory.

## Bounded update after failure on shifted inputs

The first independent CH cohort exposed a large extrapolation error. The following rule was designed after seeing that failure. Preserve that cohort as development evidence. Use GUARD as a fresh directory for the second cohort with 16 new in-distribution and 16 new shifted families. Keep the first stage frozen. Airfoil cases are still retrospective.

For each case, compare exogenous features with training ranges and the largest standardized innovation with the 99th percentile of held-out source residual peaks. Decay the contribution from Unified to zero at a quarter-range overshoot or twice the peak reference. Bound the deviation from Direct by at most one source standard deviation per channel, with a tighter limit when Direct and Anchor agree. This constrains a change in predictions. Direct itself can still be inaccurate. The single primary contrast is Guarded versus Direct on the complete standard grid, using all 32 new families. The command difference, other grids, central slab and ablations are exploratory.

```sh
python -u -m universal.guard_run "$OLD" "$NEW" "$GUARD"
python universal/guard_stats.py "$NEW/results.zip" "$GUARD/results.zip" --unified-sha256 "$SHA256" --sha256 "$GUARD_SHA256" --out "$TABLES"
python -B -m unittest universal.test_guard universal.test_guard_stats
```
