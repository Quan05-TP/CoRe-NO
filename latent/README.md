# Learning hidden motion from 75 exterior values

**Signed passed both endpoints in three of three systems against five neural controls that start from the same analytic prediction. Against the strongest of the 36 frozen methods it passed in zero of three systems.** The second finding limits claims of learned dynamics. Most of the gain over neural controls is already present before training.

We ran 552 source-only fits on two hosts with four A800 80 GB PCIe GPUs each. The [original protocol](PROTOCOL.md) covers the first 480 models, [H4](REPLICATION.md) adds 72 exploratory fits and [H5](CONFIRM_SIGNED.md) confirms those 72 without changing any weights. Test trajectories are disjoint, with 64 per system per panel, 576 total. Each supervised fold trains and validates on the other two systems. The physical families were familiar during development. The acoustic subset is a custom holdout from the validation partition. CFD and Rayleigh–Bénard (RB) use custom holdouts from training partitions. No official leaderboard or new-equation claim follows.

## What replicated

All values below are percent error reductions. The matched comparison takes the lowest error among FNO, U-Net, ConvGRU, Wave and Set with the same initial 44-law Trace forecast, loss, source splits and CUDA update cap. The full reference takes the lowest error among all 36 frozen H3 methods, including analytic controls and ablations. The reference is reselected in each paired bootstrap draw. Positive gains favor Signed. No score is pooled across H4 and H5.

| Panel | System | Matched field | Matched increment | Full field | Full increment |
|---|---|---:|---:|---:|---:|
| H4 | Acoustic | +3.72 | +10.76 | −0.07 | −0.02 |
| H4 | RB | +11.68 | +4.86 | −0.39 | −0.22 |
| H4 | CFD | +29.74 | +1.13 | −0.31 | −0.55 |
| H4 | Macro | +15.05 | +5.58 | −0.26 | −0.27 |
| H5 | Acoustic | +4.34 | +10.16 | −0.17 | −0.22 |
| H5 | RB | +8.38 | +4.93 | −0.28 | −0.19 |
| H5 | CFD | +36.55 | +1.56 | −0.64 | −1.92 |
| H5 | Macro | +16.42 | +5.55 | −0.36 | −0.78 |

The [H4 contrasts](results/signed/signed.csv) and [H5 contrasts](results/signed5/signed.csv) include seed wins, the winning reference and 10,000 paired bootstrap draws with trajectory, parameter-block and crossed seed intervals. All 12 system-by-endpoint matched comparisons met the eight-win and three upper-limit criteria. Intervals are pointwise. Baseline residual training can degrade an already strong initializer. Compared with untouched Trace, Signed's mean field error **increased** 0.044% and 0.081%, while increment error fell just 0.0067% and 0.0081%. These differences did not pass the stability checks. The signed coefficients also failed to show a stable average gain over positive-only coefficients.

## Mechanism and failure analysis

* [Trace](bank.py) conditions a mixture of oscillatory, anisotropic and advective latent states on an exterior record. It predicts frames four and five from frames one to three as a self-supervised check. These are observed exterior frames, never hidden responses. Variance reflects expected squared error about the reported action. Spatial and spectral ranges were informed by development data. The check can reweight candidate states, but dropping it did not consistently hurt both endpoints.
* [Filter](state.py) models local midpoint and signed velocity using the older Transport prior. [Observer](common.py) adjusts the new law weights and velocity using trace errors, motion alignment and uncertainty. The original learned primary Observer passed both matched neural comparisons on acoustic and RB in [H3](results/H3/endpoints.csv) and [H4](results/H4/endpoints.csv). Compared with Trace, its mean field error rose 4.14% and 3.18% and its increment error rose 5.83% and 3.65%. Without learned changes, Trace beat the union of earlier CPU and trained neural references on CFD for both endpoints on H3 and H4. Including the new ablations changes that comparison.
* [Signed](signed.py) permits cancellation among candidate increments. An exterior contrast gate shuts off the correction on [56 of 64 CFD traces on H4](results/signed/signed_gate.csv) and [55 of 64 on H5](results/signed5/signed_gate.csv). The H5 cosine of predicted versus true increments is 0.710 in CFD, 0.077 in acoustic and 0.065 in RB. Relative to predicting no change, [pooled increment MSE](results/signed5/signed_motion.csv) fell 50.32%, 0.27% and 0.14%. Both weak systems have intervals spanning zero skill.
* [Label-assisted projections](results/H5/span.csv) ask how much change a perfect selector could represent. On H5 a selector seeing the true hidden change and choosing one of 44 raw laws would recover 5.39% of acoustic change energy and 3.44% of RB change energy. An unrestricted nonnegative combination would recover about 17% in each. Signed least squares recovers about 55%, but its 44-dimensional subspace would also recover 44% for isotropic random directions and the median condition numbers exceed 1,600. These are diagnostic fits to the answers. They do not demonstrate that the exterior trace determines the weights. See [H3](results/H3/span.csv) and [H4](results/H4/span.csv).
* [H5 uncertainty](results/H5/uncertainty.csv) ranks risk usefully for Observer. The high-risk quartile has larger field error in each system. Nominal 90% marginal intervals cover 87.5% of acoustic, 93.4% of RB and 97.2% of CFD values. Treat these as approximate risk estimates. Signed has no calibrated interval output.

## Accounting and reproduction

All 552 training receipts show 11.929–12 seconds of accepted updates, eight validation checks, batch 64. Initialization, validation, query time and a final rejected block are outside this clock. Fixed covariance calculations in the shared 44-law implementation use double precision. Neural layers use FP32. Comparisons do not equate FLOPs, step counts, inference latency or CPU/GPU costs. See the [480 primary fits](results/H3/compute.csv), [72 supplementary fits](results/signed/signed_compute.csv) and [CPU times](results/H3/cpu.csv).

Use the repository root and the [Evolve environment](../evolve/README.md), with earlier raw split directories available. Supply fresh output directories on one shared filesystem. Launch each shell command concurrently on both hosts, setting RANK to 0 on the first and 1 on the second. Finish each panel before moving to the next. For one eight-GPU host use 0 1 8. The reported jobs used staged launches. The combined wrappers passed Bash syntax checks and await an end-to-end replay.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest discover -s latent -t . -p 'test_*.py'
python -Bu -m latent.fresh IDENT CHRONOS LEGACY EVOLVE H1 H2 H3
python -Bu -m latent.replicate IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 H4
python -Bu -m latent.fifth IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 H4 H5
bash latent/run.sh H3 OUT3 "$RANK" 2 4
bash latent/again.sh H4 OUT4 OUT3/models SIGNED_MODELS fit "$RANK" 2 4
bash latent/again.sh H5 OUT5 OUT3/models SIGNED_MODELS reuse "$RANK" 2 4
python -B -m latent.span H5 OUT5/public OUT5/result
python -B -m latent.crosscheck latent/results
```

The [archive verifier](archive.py) checks returned bundle hashes, labels, diagnostics and report ledgers. The cluster recomputed six metrics per distinct prediction and verified every forecast receipt. The [cross-panel check](crosscheck.py) compares weight hashes and disjoint trajectory identities. Signed H4 is in results/signed and H5 in results/signed5. Raw inputs, model weights and prediction arrays remain outside Git. Timed replays can produce different step counts.
