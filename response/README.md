# Paired residual response operator

The question is whether measurements outside an object help recover its unmeasured interior. Training objects may have sparse internal readings. The query object supplies its geometry, known drivers and only the revealed external measurements. We measure the value of preserving the correspondence between each reference object and its sparse field.

## Reproduce

Run from the repository root with the Atlas dependencies and the compiled task directories described in [Atlas data](../atlas/PUBLIC.md). The release must keep response, atlas and zero423 together under the same source root. The local suite requires AR, LDC, HX and Lake. The cluster suite adds CY, EL and PO. Use a new output directory for every attempt.

~~~sh
python -B -m unittest discover -s response -t .
python -B -m response.run --root DATA --out local_run --study local --gpus 1
python -B -m response.transfer_probe --root DATA --out local_run
~~~

Local training uses only train and validation data. The last command evaluates source-trained transfer weights on the HX **validation** split after local training, varying support from zero to 16 and 64 reference objects. Its scale denominator is fixed across these choices. The run's validation report itself uses source domains only. Choose `--gpus 0` and `--device cpu` respectively for a CPU check. Timed budgets still apply on CPU.

~~~sh
python -B -m response.plans cluster schedule.json
python -B -m response.run --root DATA --out new_study --plan schedule.json --gpus 4
~~~

The second command starts immediately on a **free** single host. For two hosts already running Atlas use [the gated procedure](HANDOFF.md) instead. Both nodes must see the same private paths. The shared dispatcher uses atomic claims, one independent training process per GPU and an all-fit checkpoint barrier before evaluation. One worker owns a row for its entire lifetime. A crashed worker, an invalid receipt or a changed deployment prevents scoring. Partial output stays available for inspection. After diagnosing a failed run, use a fresh output directory and plan. There is no automatic mid-row restart.

## Model

1. **Field prior.** Four self-attention layers encode all valid drivers. Two cross-attention layers read arbitrary spatial queries and sensor sites. Each query sees the same context independently of the requested query mesh. There is no target interior label input. A shared single-domain branch fits a regularized low-dimensional trend on training cases only. Repeated anchors use a polynomial driver map and inverse-distance extension. Other layouts use low-order moments of boundary features and a separable spatial polynomial. The branch is disabled for joint and transfer training. Reconstructing the same training data is required to load these nonpersistent coefficients.
2. **Measurement innovation.** A time-conditioned scalar head predicts a sensor from known drivers. Only observed sensor residuals enter a centered nonlinear response. The field loss does not backpropagate through the subtracted predicted measurement. A separate masked squared loss trains that predictor with weight 0.01. A zero mask gives an exact zero direct measurement correction. Full histories on reference objects remain available in transfer even when the query mask is empty. Nested measurement masks share one prior calculation.
3. **Paired transfer.** An episode contains disjoint query and support groups from one physical system. The model projects driver features and visible histories to object descriptors. For centered support descriptors X and query features Z it solves a small ridge system with kernel XXᵀ / d and regularization 0.1. Signed weights are adjusted to sum to one. Each reference supplies a sparse residual field formed by subtracting its detached prediction from its labels. Spatial kernels transport residuals onto the query coordinates before combination by the signed object weights. A coincident reference location has priority in interpolation. The learned contrast is combined with a second kernel from raw driver means and standard deviations. For that kernel we select linear or linear-plus-quadratic regression by the analytic leave-one-out errors of reference field moments, with a fixed, centered design. Only the response of each omitted reference is excluded in PRESS. The design and normalization still use the full support set. A low ratio R of squared leave-one-out error to signature variance reduces the learned correction, using R / (R + 0.05) as its weight. This ratio concerns reference moments and does not guarantee interior accuracy. The tiny driver systems are solved in double precision. The estimator is differentiable through the neural descriptors and learned gates. It uses disjoint episode sampling, with no separate out-of-fold model training. Calibration of predictive uncertainty is outside this mean reconstruction study.

## Controls and budget

The predeclared plan is produced by [plans.py](plans.py). It contains 660 rows, seeds 13, 29, 47, 71 and 101. There are 295 timed single-system, 25 timed joint, 240 timed leave-one-system-out and 100 matched 3000-step rows. Timed caps per fit are respectively 900, 1500 and 1200 seconds. The matched-step guard is 3600 seconds. Native TNP and GlobalGaussian use their ATLAS likelihood objectives, with additional MSE controls on AR and CY. The schedule uses a single prespecified learning rate 0.001 across models. Closed-form controls can finish early. Reports include actual seconds, parameter counts, peak GPU allocation and update counts. Timed budgets include preprocessing and validation. An indivisible evaluation or final checkpoint may overshoot slightly. Identical elapsed-time ceilings do not imply identical FLOPs.

- Direct uses raw readings with the same field backbone and averages reference residuals uniformly. NoInnovation removes the measurement correction. NoTrend removes the fitted source trend.
- DriverRidge fits an affine ridge regression on driver moments and transports reference labels with the same spatial kernel. It uses no gradient updates. Its zero-reference prediction is zero in the declared units. DriverPRESS uses the same reference-only kernel selection as Response without a learned correction. This is the primary control for isolating the contribution of the learned branch. Repeated seeds of these deterministic controls are not independent fitted predictors.
- Unpaired cyclically misaligns reference descriptors and residuals. PairAttention uses similarity-weighted residuals and raw readings. Both have access to the same reference observations. The legacy controls receive the shared summary and normalization, so their comparisons alone cannot identify a benefit of preserving pairs.
- Reference objects and query objects never share a group. For transfer, source fitting excludes the target system. Scoring uses 0, 16 and 64 labeled reference objects from the target train split, never the target test object's field. The full target train standard deviations are available only to the reporting metric at zero support.
- AR and CY have optional sensors. K0, uniform K16 and a cyclic reassignment of already visible K16 readings are scored. Other systems measure how accurately known drivers determine a field. HX and LDC validation queries reuse known outer coordinates. Center generalization requires the frozen test.
- Frozen scores aggregate within independent groups before averaging groups and pairing by seed. Inspect the paired differences, cost table, sensitivity intervals and all systems including losses. The two-sided sign test cannot yield p below 0.0625 from five non-tied seeds. These experiments do not establish statistical significance or novelty by construction.
