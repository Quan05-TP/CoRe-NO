# Exterior histories and hidden responses

Three public simulation families provide 883 trajectories. The task is to forecast the unobserved central 10×10 patch of a 20×20 grid. Exterior readings are masked before pooling. Each scalar reading is a spatial cell mean. This protocol tests a fixed resolution and three specific observation geometries. It does not establish generalization to a new resolution or to experimental sensors.

## Result on the local GPU

The code and analysis plan in [fb03b2e](https://github.com/Quan05-TP/CoRe-NO/commit/fb03b2e6b15a1b9e348f0d30d1561b26a1fe43ca) preceded test scoring. The accompanying numbers are from a local RTX 4060 Laptop GPU for the neural controls and CPU for the analytic methods. The digest for the sealed prediction inventories was `a3d8844d89d5ebbf8fe9bee85165f5f1cf0d768a772cbe2255bdd6bd97c89ca9`. See [paired comparisons](results/three/paired_one.csv), [per-family results](results/three/detail.csv), [fixed controls](results/three/fixed.csv), and [budget sensitivity](results/three/either75.csv).

The primary Transfer estimator improves mean per-trajectory RMSE by **0.29%** relative to the strongest external control selected separately for each family under the same three-frame observations. The bootstrap 95% interval for the error ratio is 0.9843–1.0162. None of the three families passes the stability test. Error increases by 0.37% against all controls including ablations. The deeper 6×6 region has 0.66% higher error against the strongest external controls. The independent systems are too few to infer population-level performance across PDEs.

| Held-out family | Test trajectories | Transfer | Strongest same-input control | Control RMSE | Error reduction | Reduction vs AKR |
|---|---:|---:|---|---:|---:|---:|
| Acoustic scattering | 64 | 0.19385 | Harmonic | 0.19776 | +1.98% | +7.31% |
| Compressible CFD | 64 | 3.87473 | Exterior mean | 3.85600 | −0.49% | +6.45% |
| Rayleigh–Bénard buoyancy | 35 | 0.034345 | Exterior mean | 0.034131 | −0.63% | +17.61% |

The three-family mean reduction against this implementation of adaptive kernel regression (AKR) is 10.46% with an error ratio interval of 0.8654–0.9263. The reductions versus FNO, U-Net and ConvGRU are 14.27%, 11.51% and 10.24%. These comparisons use the same readings. A post-score sensitivity check gives each external control the option of either 75-reading layout. Transfer then has **0.86% higher error** overall and **2.39% higher error** in the core. Both best-control comparisons use test-set oracles and reselect within bootstrap replicates. A deployed model cannot make this choice from the test labels.

### What the mechanism changed

* Three frames of 25 sites reduce error by 13.18% against this estimator's 75-site snapshot and by 10.42% against a 25-site snapshot. The static versions also have fewer candidate laws. Retaining the full temporal architecture and retraining it with three repeated copies of the last frame gives a 7.22% advantage to real histories. Swapping the first two frames during fitting and evaluation changes the mean by just 0.045% (ratio interval 0.9931–1.0061). [Timing controls](results/order/fixed.csv) support a benefit from multiple observations and leave the direction of time unresolved.
* The learned correction switches off for acoustic and buoyancy transfer. Their outputs match Replay exactly. In CFD the correction increases error by 0.13% versus Replay. The evidence-conditioned kernel has 0.007% higher error on average than the global version. These data offer no support for the correction as the source of the advantage.
* [Post-score decomposition](results/three/decomposition.csv) separates the squared error of the patch mean from the error after removing each patch's spatial mean. The centered prediction RMS relative to truth is 18.0% for acoustics, 8.5% for CFD and 36.5% for buoyancy. Relative to predicting no spatial variation, centered MSE falls 6.36% and 1.92% for acoustics and CFD but rises 4.38% for buoyancy. A model that gets the average right can still fail to recover the field.
* An additional **within-family** probe uses the same buoyancy observations and predicts vertical velocity at the final observation time. There are 35 paired test trajectories. Three-frame Transfer loses to AKR by 3.58% and to snapshot U-Net by 30.54%. Its own snapshot also beats its history variant. The common input normalization removes the absolute offset and scale on this probe. RBv shares the RB trajectories and is excluded from all three-family averages.

### Identifiability

For two trajectories with RMS observation distance d, a noise radius of d/2 admits their common midpoint. The triangle inequality then implies that any deterministic estimator incurs response RMSE at least half the response distance on one of them. The result is a finite-pair worst-case bound. It makes no claim about typical clean-sample error.

Among test pairs with at least one training standard deviation of response separation, at 0.5 training standard deviations of RMS measurement noise the number of ambiguous pairs changes from 34 to 35 in CFD, 70 to 109 in acoustics and 22 to 4 in convection when the snapshot is exchanged for three frames. At noise radii through 0.3 none of these large-gap pairs qualified in the three primary tasks. The high-noise counts are descriptive and depend on the chosen threshold. [All thresholds](results/ambiguity/changes.csv) include newly ambiguous pairs. The separate k-nearest-neighbor diagnostic uses target-family training labels for retrospective analysis. Its intervals cannot be used as calibrated transfer uncertainty.

## Protocol

Each main family contributes 192 training and 48 validation trajectories. Each outer fold trains on two families and predicts the third using no training or validation examples from that family. Pilot development examined training examples from all three families. This is an algorithm-development study with held-out trajectories in known benchmark families. Additional test families would be required for a prospective confirmation. The PDEBench file uses a deterministic trajectory partition. The Well uses its published splits with additional exclusions for previously examined conditions. Source manifests bind the prior sample IDs and the new data. The public sources are [PDEBench](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-2986), [The Well acoustic scattering](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions) and [The Well Rayleigh–Bénard](https://polymathic-ai.org/the_well/datasets/rayleigh_benard/).

| Family | Observed indices | Response index | Field |
|---|---|---:|---|
| CFD | 8, 9, 10 | 13 | Pressure |
| Acoustic | 40, 45, 50 | 60 | Pressure |
| RB | 90, 95, 100 | 110 | Buoyancy |
| RBv | 90, 95, 100 | 100 | Buoyancy to vertical velocity |

Transfer evaluates 38 space-time covariance models with different spatial scales, temporal correlations, frequencies and advection velocities. Each predicts held-out exterior sectors from other sectors and forecasts the last frame from the earlier pair. The retained readings determine the variance in each fold. The resulting Gaussian pseudo-scores weight ordinary kriging maps and localize a kernel on signed readings. A source-trained ridge correction fits the residual. The three-frame forecast averages two and three future intervals without a task identifier. Snapshot estimators use six spatial models and no explicit temporal lead. The two source families swap training and validation roles to select regularization and shrinkage. The final correction is refit on pooled source training data. All methods receive the same normalized observations within a layout. The RBv branch uses supervised response maps, without a same-unit residual connection.

The four neural controls each receive 512 AdamW updates with batch 64, eight validation checkpoints and eight seeds (0 through 7). Ridge, KRR, AKR and Transfer compare eight configurations using the permitted sources. AKR includes 12 object kernels and five spatial filters with a leave-one-out convex mixture. The neural models and kernel controls select on pooled source validation. Transfer uses source swapping, with Pooled as its ablation. Timings include different hardware and analytical methods share computation. Exact FLOPs, wall time and search costs are **not matched**. The main table comprises 384 neural fits and 132 deterministic layout-task-method fits. Eight identical receipts per deterministic fit allow pairing with stochastic controls and provide no additional independent samples.

The primary endpoint is mean trajectory RMSE over the 100 missing cells. Equal-weight averages use within-family ratios. The 10,000 draws pair trajectories across methods and also check seed resampling and whole physical-parameter blocks for RB (17 settings). Stability requires eight seed wins and all three upper 95% bounds below one. The intervals are pointwise with no multiplicity correction. The secondary 6×6 core, timing perturbations and ambiguity analyses supplement the primary endpoint. Budget sensitivity and error decomposition were added after scoring.

## Reproduce on Linux

From the repository root use Python 3.10+, NumPy, PyTorch with CUDA, SciPy, h5py and requests. Keep the sibling ident, nextop and unified packages in the checkout. The first command recreates the exclusion manifest if the prior export is unavailable. Use a new shared experiment directory.

~~~bash
python -B -m ident.public_grid --out external --tasks CFD Acoustic RB
python -Bu -m chronos.download external raw --tasks CFD Acoustic RB RBv --workers 8
bash chronos/run.sh raw public out 0 1 8
python -B -m chronos.decompose raw out
python -B -m chronos.budget out
python -B -m unittest discover -s chronos -t . -p 'test_*.py'
~~~

For two hosts with four cards each, run the following commands on the respective hosts with the same shared paths. Each worker owns one seed. The first host exports the public files, computes the analytical controls and scores after the second host completes. Supply the same paths and arguments to resume an interrupted worker.

~~~bash
bash chronos/run.sh raw public out 0 2 4
bash chronos/run.sh raw public out 1 2 4
~~~

The training modules open only the exported files. The exporter omits test labels. The audit step checks sample alignment, full method inventory, hashes and scoring receipts. Logical separation assumes trusted code and a shared filesystem with hard-link support. To externally witness a seal, run the stages in run.sh separately and retain the printed digest before scoring.
