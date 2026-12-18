# Does a learned phase propagator recover interior dynamics?

**Neither primary method passed both tests in any of the three systems on H2.** The strongest evidence that ordering helps comes from compressible CFD. A model that uses historical order can still predict the wrong change between two future fields.

The [H1 protocol](PROTOCOL.md) and [H2 confirmation plan](CONFIRMATION.md) were committed before their respective scores in [daa5d82](https://github.com/Quan05-TP/CoRe-NO/commit/daa5d82a2123ad57c47b5ecbc1d519490b889b15) and [2043154](https://github.com/Quan05-TP/CoRe-NO/commit/2043154e9f6f14e9a592b7f416ebc4577884cb94). The [384 trajectory identifiers](results/ids.csv) cover two disjoint panels of 64 trajectories per family. Acoustics uses the official test set. CFD and Rayleigh–Bénard convection (RB) use custom holdouts from training partitions. Each supervised fit excludes its target family from training and validation. The benchmark families were familiar during development. Transfer to previously unknown equations remains open.

## H2 confirmation on eight A800 GPUs

All predictors see the same 15 exterior sites at five successive frames and forecast two 10×10 central fields. Field is the mean trajectory RMSE over both leads. Change is RMSE of their signed difference. A positive percentage means lower error. Macro gains average three within-family ratios. Controls are reselected for each family, endpoint and paired bootstrap draw.

[Phase](neural.py) learns how to evolve the phase, amplitude and damping of spatial modes. Every prediction passes through the propagator. The [matched comparison](results/H2/neural.csv) uses seven neural methods with the same initial wave law. Bag sorts the history first. Other baselines start with a zero residual. Every fit has an eight-second CUDA update allowance, eight validation checks and a batch size of 64. [All 168 receipts](results/H2/compute.csv) show 7.938 to 8.000 seconds of accepted updates. Setup, rejected blocks, validation and inference are excluded. FLOPs and wall times can differ.

| System | Strongest neural field control | Phase field gain | Strongest neural change control | Phase change gain |
|---|---|---:|---|---:|
| Compressible CFD | ConvGRU | −3.84% | FNO | −18.91% |
| Acoustic scattering | Bag | −0.01% | Bag | −0.28% |
| RB | ConvGRU | +0.43% | Bag | +0.41% |
| Macro | | **−1.14%** | | **−6.26%** |

[Spectrum](spectrum.py) is a separate analytic estimator. It mixes fast and slow dispersion laws and anisotropic spatial priors by fitting the observed trace. Analytic methods run on CPU with separate cost accounting. The [external comparison](results/H2/report/Spectrum/detail.csv) includes strong earlier analytic models.

| System | Field control | Spectrum field gain | Change control | Spectrum change gain |
|---|---|---:|---|---:|
| Compressible CFD | Shrink | −0.30% | Modes | −0.15% |
| Acoustic scattering | Harmonic | +0.48% | Shrink | +0.35% |
| RB | Shrink | +0.64% | Shrink | −0.05% |
| Macro | | **+0.28%** | | **+0.05%** |

The [macro ratios](results/H2/report/Spectrum/summary.csv) have paired 95% intervals of 0.9849–1.0104 for field and 0.9980–1.0016 for change. Inner 6×6 field error rose 0.99%. With ablations included, field error rose 0.44%. The simpler Transport ablation had lower field error on all three systems. Comparisons to [adaptive kernel regression alone](results/H2/report/Spectrum/fixed.csv) show stable gains in all three families, averaging 15.37% for field and 12.57% for change. Using only that comparison would overstate the results.

Each stability decision requires eight wins and upper pointwise 95% ratio bounds below one under paired trajectory, physical block and crossed seed resampling, with 10,000 draws. RB has 26 parameter groups. Repeated deterministic predictions contribute no extra independent evidence. H1 and H2 are reported separately.

## What the model learned

* In [H1](results/H1/neural.csv), Phase reduced field error by 9.83% against the best of FNO, U-Net and ConvGRU at 12 seconds. Against [all external controls](results/H1/time/report/Phase/summary.csv) field error rose 10.84%. A [common prior](results/phase_prior/matched.csv) also removed the neural advantage. [Spectrum](results/H1/time/report/Spectrum/summary.csv) reduced mean field error by 1.47% on H1. That advantage weakened in H2.
* [Reversing four historical frames during both training and testing](results/phase_reorder/direction.csv) holds the final frame fixed. The ordered model reduced field error by 26.03% in CFD, with gains of −0.03% and −1.80% in acoustics and RB. In H2 it beat the permutation-invariant Bag by 15.52% on CFD field error.
* [Pooled H2 increments](results/H2/motion.csv) expose a direction error. Phase predicts 74.3%, 19.4% and 16.7% of true RMS motion in CFD, acoustics and RB, with cosines of 0.256, 0.039 and 0.055. Its pooled change MSE exceeds the zero-change reference in all three. Spectrum predicts less motion with higher cosine in all three. This diagnostic uses a different aggregation from the primary mean trajectory RMSE.
* [Longer training](results/long4096/steps/report/Wave/summary.csv) and [heavier increment loss](results/delta2048/steps/report/Wave/summary.csv) are exploratory Wave runs on the older Evolve panel. The second run also changes validation and training length. Neither establishes the effect of a single hyperparameter on Phase.

## Post-score tests of propagation direction

The [paired sensor experiment](PAIRED.md) reused H2 and retrained all seven models. Replacing near-boundary coverage with depth pairs raised mean field RMSE by 7.28% for Phase and 2.20% for Spectrum. This design gives no evidence to replace the original ring.

A second diagnostic asks whether adjusting the predicted motion amplitude alone could rescue Phase. For pooled predicted and observed increments with RMS ratio r and cosine c, scaling predictions by a gives normalized MSE of (ar − c)² + 1 − c². The minimum over one scalar per family is 1 − c². The [H2 post-score lower bounds](results/H2/amplitude.csv) use target labels and cannot be used as deployable scores. Even with the optimal scalar, Phase reaches 0.9347, 0.9985 and 0.9970 in CFD, acoustics and RB. Unadjusted Spectrum reaches 0.8235, 0.9926 and 0.9968. No family-wide scalar on Phase increments can close those gaps in this pooled metric. This bound does not apply to spatially or temporally varying corrections or to the mean trajectory RMSE.

Run `python -B -m phase.amplitude phase/results/H2/motion.csv amplitude-copy.csv` to reproduce the decomposition.

## Reproduction and audit

Use the repository root, the [Evolve environment and earlier split manifests](../evolve/README.md), and fresh output directories. Replace uppercase path arguments with the actual directories. Keep labeled raw files separate from model inputs.

```bash
python -B -m unittest discover -s phase -t . -p 'test_*.py'
python -Bu -m phase.data IDENT CHRONOS LEGACY EVOLVE H1_raw --workers 12
python -Bu -m phase.confirm IDENT CHRONOS LEGACY EVOLVE H1_raw H2_raw --workers 12
# On two hosts with the same shared filesystem, one command per host
bash phase/run.sh H1_raw H2_raw SHARED 0 2 4
bash phase/run.sh H1_raw H2_raw SHARED 1 2 4
# Or use one eight-GPU host with a fresh directory
# bash phase/run.sh H1_raw H2_raw SHARED 0 1 8
```

The reported runs used staged launches. The combined [launcher](run.sh) has passed Bash syntax validation. An end-to-end replay through that wrapper is pending. CUDA time limits allow step counts to vary. H1 contains 840 neural fits across the two main budgets and three supplementary runs. H2 uses 168 source-only fits frozen before query evaluation. The combined launcher covers these runs. Older Wave probes and local publication of historical tables are separate.

```bash
python -B -m phase.audit_arrays H1_raw SHARED/H1/time SHARED/H1/steps SHARED/relative/time SHARED/shared/time SHARED/reverse/time
python -B -m phase.audit_arrays H2_raw SHARED/H2
```

The array audit checked 2,952 prediction and score records across six suites. It verified hashes and recomputed six metrics for each distinct file content within a task and suite. Counts include repeated analytic forecasts and interventions. [Recorded hashes](results/archives.json) also cover two older Wave runs. The [archive verifier](archive.py) checks the original result bundles and earlier local split files. Raw arrays, weight files and transfer archives remain outside Git.
