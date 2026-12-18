# Two-lead transfer from an exterior trace

## Claims and decision rule

The question is whether a method recovers motion inside a blind region from the evolution of exterior observations when all supervised data come from two other physical systems. Each outer fold excludes every label and population statistic from its target family during fitting and validation. The design was developed using training examples from these same benchmark families, including the relative sizes of increments and field variation. The three families therefore test transfer under a fixed algorithm, with fresh trajectories. They cannot establish generalization of the design process to an entirely new PDE.

The main endpoint averages per-trajectory RMSE across two leads and all 100 hidden cells. An essential secondary endpoint scores the **increment** between predicted fields against the true increment. Other endpoints are each lead, the unobserved inner 6×6 square and the centered field with each spatial mean removed. An improvement on levels alone is insufficient to establish temporal identification. Report all six endpoints. The primary neural hypothesis is Wave. The second hypothesis is the analytic Shrink estimator, with unshrunk Modes reported separately. No selection between these hypotheses based on test performance.

Each method is evaluated against the strongest external control per task. The external controls are FNO, U-Net, ConvGRU, the last exterior mean, a history mean, harmonic continuation, ridge, Gaussian KRR, adaptive kernel regression, a space-time Matérn GP and delay-coordinate DMD. All receive exactly the same 75 readings. The controls compete separately for each endpoint. Re-select the best inside every paired bootstrap replicate. An additional comparison includes ablations. The per-task best control is a retrospective reference, unavailable for prediction.

Report all three systems and the equal-weight mean of within-system ratios. Use 10,000 resamples, including trajectory draws, physical parameter blocks for convection and crossed seed-trajectory draws. A stable improvement requires all eight paired seed wins and upper 95% ratio bounds below one under each scheme. The intervals are pointwise, conditional on the selected systems. They have no multiple-comparison correction. Analytic methods have one deterministic fit, stored eight times for alignment. Measurements on the same objects across the two compute regimes are dependent.

## Measurement and supervision

Each trajectory contributes one seven-frame window. Five consecutive frames are inputs at 15 fixed sites around the blind square on a 20×20 grid. The next two frames are targets at its center 10×10. The physical interior is masked before pooling observations. Only 75 scalar readings are exported to the prediction worker per test trajectory. The final-frame sensor mean and five-frame RMS about that mean give an affine normalization. The same transform is used for labels and inverted before scoring. No task identifier, time in physical units or true PDE coefficient enters any predictor.

| Family | Observed frames | Future responses | Test split |
|---|---|---|---|
| PDEBench compressible CFD pressure | 6–10 | 11, 12 | Custom holdout from official train |
| The Well acoustic inclusions pressure | 46–50 | 51, 52 | Official test |
| The Well Rayleigh–Bénard buoyancy | 96–100 | 101, 102 | Custom holdout from official train, 26 parameter groups |

The source archive has 192 training and 48 validation trajectories per family. Every main fit uses 384 training and 96 validation examples from the two sources. Each test family contributes 64 additional trajectories excluded from the earlier ident and chronos manifests. The earlier RB pilot conditions were also excluded. These are spatial cell averages on a controlled grid, with one fixed sampling geometry. The design does not test changes of resolution or measurements from physical instruments.

## Models and interventions

Wave lifts the current state and four bounded, signed differences from the sensors. A shared network infers spatially varying damping, restoring force, equilibrium, directional coupling and an initial velocity. Two successive updates use the same coefficients. The velocity is bounded by three normalized units per update. This bounds individual steps without ensuring long-run stability or proving causal identification. Set uses the identical network, input count, optimizer and parameter count, with permutation-invariant features of the first four frames. Reverse presents the first four frames in reverse order to the trained Wave while preserving the final measurement. Persist supplies five copies of the last frame and recomputes normalization. These two interventions are inference stress tests, so distribution shift is possible.

Modes marginalizes eight damped plane-wave covariance hypotheses using the restricted likelihood of the measured trace. The prior averages nine radial bands with 24 angles under a dispersion law ω = c|k|. Linear conditioning with an unknown constant offset maps the history to both leads. Each space-time covariance is positive semidefinite because its terms are sums of products of cosine covariances with an exponentially decaying temporal covariance. The ridge term ensures invertibility. The mixing rule uses a fixed likelihood temperature. The faster four hypotheses receive posterior mass p. Shrink multiplies centered spatial variation by 0.65 + 0.35p and the remaining inter-lead contrast by 0.35 + 0.65p. These heuristics were chosen after observing development data. They do not provide calibrated uncertainty. A separate reversed history, fast-only, slow-only, uniform and frozen-first-lead control isolate these choices. Zero-motion predictions are also present among external controls.

## Compute and verification

Five neural models with approximately 72–81k parameters share FP32 AdamW, batches of 64, eight selection points and a joint field RMSE loss plus 0.35 times the increment RMSE. Select by source validation level RMSE. In the main regime each network receives up to four seconds of CUDA-event training per fit. Blocks of 16 updates that would exceed the cap are discarded and accounted separately. Preparation, verification, checkpointing, validation and inference are outside the budget. In the second regime each receives 512 updates. Log actual CUDA time, accepted and attempted steps. This controls training time and optimizer steps separately. It does not equalize FLOPs, search cost or CPU time. Analytic controls use the same observations with up to eight validation choices each and have separate timing. Neither comparing CPU and GPU seconds directly nor counting copied prediction records as training repetitions is appropriate.

Seal both complete prediction matrices before scoring. The export, source, algorithm and prediction receipts support local audits. The scoring program reads the test target arrays only after both inventories are sealed. The sealed data reside on the same filesystem, so process separation is a protocol safeguard, not an independent access-control guarantee.

## Reproduction

Use Python 3.10+, NumPy, CUDA PyTorch, SciPy, h5py and requests at repository root. Keep the ident and chronos packages and their dependencies. The three input directories below are the earlier public_grid export, chronos export and early chronos exclusion manifests, respectively. The test identity lists in results permit checking the holdouts. The full input files and login information are excluded from version control.

~~~bash
python -Bu -m evolve.data ident_sources chrono_sources raw --legacy early_sources --workers 12
python -B -m unittest discover -s evolve -t . -p 'test_*.py'
bash evolve/run.sh raw public out 0 1 8
~~~

For two four-GPU nodes on a shared filesystem launch these on the respective machines. Use new paths for a new run. Each slot owns one seed and processes both budgets. Rank zero verifies and scores both after all workers finish.

~~~bash
bash evolve/run.sh raw public out 0 2 4
bash evolve/run.sh raw public out 1 2 4
~~~
