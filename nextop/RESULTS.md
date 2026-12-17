# External-only field reconstruction on six public systems

## Question and comparison

Can a method reconstruct responses at unmeasured sites using only external data from the target and sparse labeled fields from reference objects? We tested two strategies on the same training objects and the same public inputs. We fitted each system separately. This is a secondary evaluation of previously examined public objects. Neither strategy establishes transfer without fitting on the destination system.

**General** applies Propagate with a layout check and signed excitation selection. **Routed** applies a preassigned structure-specific arm to each pair of systems. The comparison script at f73f665 specified both strategies before this replay. The [schema recognizer](structure.py) was then checked on training data against those assignments. The actual fits used the named arms. The schema requires known channel semantics and is only checked for these six adapters.

The main comparator is the best validation mean among ten common baselines, QPE, NoCompression and each task's specialists. We use the mean of per-object quadrature RMSE with training-only channel normalization. Lower is better. All error ratios divide by the control within task, then give equal weight to each of the six systems. The paired analysis uses 10,000 draws. Simultaneous intervals use a maximum standardized log-ratio statistic over 282 comparisons and fix the observed repeats. They quantify object sampling uncertainty for the specified tasks.

| System | Objects | Control | Control RMSE | General | Routed arm | Routed RMSE | Routed / control, simultaneous 95% interval |
|---|---:|---|---:|---:|---|---:|---|
| Heat exchanger | 310 | IDWRidge | 1.60485 | 0.34740 | Continuity | 0.26761 | 0.16675 [0.16655, 0.16695] |
| Lid-driven cavity | 988 | RotationDirect | 0.020256 | 0.019014 | Continuity | 0.015209 | 0.751 [0.739, 0.763] |
| Elasticity | 256 | DeepONet | 0.47285 | 0.42192 | WeakModes | 0.028410 | 0.060 [0.050, 0.072] |
| Poisson | 256 | GlobalGaussian | 0.16979 | 0.55422 | WeakModes | 0.059456 | 0.350 [0.308, 0.398] |
| Cylinder flow | 100 | CNO | 0.58064 | 0.52455 | Flow | 0.56609 | 0.975 [0.945, 1.006] |
| Airfoil | 496 | PanelDirect | 0.56492 | 1.05976 | Flow | 0.53727 | 0.951 [0.899, 1.006] |

General wins four systems. Its geometric and arithmetic means of ratios are 1.0005 and 1.3485. Routed wins six point estimates with means 0.3670 and 0.5423. Four simultaneous intervals exclude parity in the favorable direction. Those four fits are deterministic, so the repetitions provide no independent evidence of training stability. The HX ratio interval before rounding is [0.16655, 0.16695]. Flow wins on only 179/496 airfoils, with one poor repeat.

Selecting the strongest standard control on test as a descriptive sensitivity check gives Routed six wins and ratios 0.3683 and 0.5439. Including **all** alternatives, even shared-prior controls, other new arms, and ablations, gives the following more demanding comparison.

| System | Strongest remaining arm on test | RMSE | Routed gain |
|---|---|---:|---:|
| HX | ContinuityPRESS | 0.267611 | within 0.00001% |
| LDC | ContinuityPRESS | 0.015072 | −0.91% |
| EL | Variational | 0.028239 | −0.60% |
| PO | GlobalGaussian | 0.169789 | +64.98% |
| CY | Propagate | 0.524549 | −7.92% |
| AR | FlowRidge | 0.489237 | −9.82% |

Only PO is first here. The geometric ratio is 0.8658, the arithmetic ratio 0.9238. On resampling objects and seeds the arithmetic ratio interval becomes [0.881, 1.003]. The aggregate improvement relies heavily on PO. Taking the lowest value of every row after seeing the test would overstate the result.

## Evidence for mechanisms

- **HX and LDC.** Against IDWRidge and RotationDirect, mean paired field-difference RMSE drops by 84.09% and 27.96%. We used 155 and 494 disjoint pairs in hashed order. Differences cancel a common spatial offset. The shared pattern of the residual still accounts for 99.34% of HX squared error and 68.59% on LDC. On HX, removing the proposed flux contrast increases full error from 0.26761 to 0.41074. On LDC the four-channel rule cannot fire. A kernel using the same transformations and support geometry is competitive on both.
- **PO and EL.** Removing the entire calibrated physical intercept from the fitted weak model on development raises PO RMSE from 0.03522 to 0.47772. For EL the same intervention gives 0.02387 versus 0.02399. The coupled boundary lift and shared field solve different problems. Switching from 169 cosine terms to seven polynomial terms is slightly better on EL. A free shared field cannot recover arbitrary object-specific body forces.
- **Flow.** CY favors the broad coordinate model. In AR training and validation only exterior points are labeled, whereas test is the near-body core. The three Flow test errors were 0.7400, 0.4303 and 0.4416. FlowRidge uses the same features and gates. Its much lower fit cost and lower mean test error must be reported.
- **Coverage.** Across the other development cohorts, Propagate trails Kernel on Darcy by 4.09%, GlobalGaussian on Transport by 1.21%, and GlobalGaussian on retrospective Lake by 48.42%. No new real-data test claim is made for those cohorts.

## Controlled synthetic holdout

The synthetic examples use 512 sparse training objects, 192 labeled points per object and 256 new test objects per task. Each shift group has 64 objects and 484 center queries per object. The generator and propagation dictionary share domain knowledge, including the wave time. The numerical controls know the governing equations and material encoding.

| System | ID | Geometry shift | Frequency shift | Joint shift | All | Best common baseline | JointModes | Known equation, 24 by 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coated | 0.01752 | 0.02941 | 0.01885 | 0.02678 | 0.02314 | 0.06451 | 0.02397 | 0.00441 |
| Pulse | 0.28796 | 0.29691 | 0.57299 | 0.51603 | 0.41847 | 1.22488 | 0.42111 | 0.31141 |

The best common baseline is GlobalGaussian in both. Against ModeOnly, learning a closure reduces RMSE by 59.81% and 23.30%. Against JointModes, imposing the signed linear structure adds 3.46% and 0.63% respectively, with Holm-adjusted paired bootstrap p values 0.0054 and 0.189. Frequency shift is a clear weakness of Pulse. These are constructed operators with known structure.

## Execution and limits

The Atlas recovery scored 925 evaluation jobs under its original protocol. The later 705 fits comprise 363 initial fits, 165 expanded fits, 48 propagation controls, 18 mesh controls and 111 task-specific comparisons. There are 441 final-checkpoint forecasts on public data and 120 on constructed holdouts. Analysis code is in [compare_public.py](compare_public.py), [differences.py](differences.py) and [audit.py](audit.py). See [MECHANISMS.md](MECHANISMS.md) for the mathematical assumptions.

The new panel uses at most 512 training objects and 96 validation objects, 3 repeats (13, 29, 47), no internal target sensors and a nominal 30-second fit cap including setup. Timed heads check every four updates. Analytic fits use their actual cost. Hardware time, steps, inference cost, priors and FLOPs differ. HX and LDC use full center grids. CY uses one hashed window per trajectory. AR, EL and PO use 256 systematic area draws per object. Different support, sensor and sampling protocols preclude comparing these absolute scores to the original Atlas main table.

The original public seal SHA-256 was `8f79b1840f689824336693db1a585729b102dd149d8bd3420bcdaf3b049d353e`, prediction manifest `cf25a88bd910662abd379877501a1a0fccda25eb2413ae14b7963dcc876ff710` and score receipt index `6ed707a5e87490a3f9dc4632fd1ca07a356f70663a4979355155617a9e43b80d`. The synthetic seal was `9514e8b481c85789fc1e1d9ffb87ec8d43346df529739e6a40b298b6cb82ec94`. Hashes bind those specific runs. Fresh runs have new timings and paths.

## Fixed-step follow-up on two flow systems

This follow-up is exploratory and reuses the scored public objects. Seeds 71, 101, 131, 151, 173, 197, 211 and 233 share minibatch draws within system and the same cosine schedule within budget. Each budget starts afresh and rescales the schedule to its own length. The two budgets do not share an identical training prefix. The analytic reference runs once per system and schedule. The 74 short entries and 17 long entries are separate from the 705-fit comparison.

| Method | Airfoil, 2048 | Airfoil, 8192 | Cylinder, 2048 |
|---|---:|---:|---:|
| Propagate | 1.16911 | — | 0.52467 |
| PanelDirect | 0.57864 | — | — |
| FlowRidge | 0.48924 | 0.48924 | 0.71539 |
| Flow | 0.45121 | 0.54449 | 0.62580 |
| Clip | 0.56119 | — | 0.58729 |
| Tether | 0.47998 | 0.47117 | 0.58555 |

Flow improves on outer validation from 0.09876 to 0.07918 yet gets worse in the hidden core on all eight paired runs. Tether improves on all eight, beating FlowRidge on all eight at both budgets. Short Flow still has the lowest mean. On the cylinder the general method stays ahead of every tested wake variant.

For feature row f, set H to the training quadrature mean of outer products plus 0.0001 I and h to the square root of f H⁻¹ fᵀ. Let c be the 95th percentile of training h with floor 0.001. Clip learns a tanh-bounded residual on the same physical features around the fixed ridge prediction. Tether multiplies that residual by min(1, c/max(h,0.001))². Thus for output scale s the correction magnitude is bounded by |s| times this gate, decaying quadratically in high leverage regions for fixed s. This bound controls correction size only. It cannot ensure that the reference is correct. Separate unseen geometries and a newly frozen protocol are necessary to validate the mechanism.

Run [wake_check.py](wake_check.py) with the original source path on PYTHONPATH after the public seal exists. Use a separate output and the forecast action on slots 0 through 7. Next run commit once, record its SHA-256, then score. For the longer run use [make_long.py](make_long.py) to produce the exact derived script in a separate directory, leaving the sealed source tree intact. Short and long score hashes are `e8e14dbd0d6727ee63a751e4fcbd74c349907a9004f1a1427d43ceec84f2a55f` and `6143548c33880b3b55d2c845f9426e76d5a002e09ba4a04f9bd1ab924d889cd0`.
