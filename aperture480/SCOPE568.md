# What would a positive result show?

## A comparison boundary

The application is sparse optoacoustic imaging under uncertain detector
response. The main estimand is initial pressure in the simulation, given a
single 32-receiver waveform restricted to its first 320 Fourier bins. The
experiment uses both published [OADAT](https://arxiv.org/abs/2206.08612)
simulation geometries. We impose interventions in observation space. They
are neither evidence of the prevalence of these effects on clinical scanners
nor simulations of arbitrary variations in tissue sound speed.

The secondary task translates a sparse backprojection to a dense one.
It has its own inputs, baselines and outcomes. Both are within-geometry
experiments. A blind test index is an unseen object, not an unseen physical
law. The simulator, imaging system and development data are shared across
parts of the study. The [earlier Vessel study](DEV481.md) was used for
development and cannot establish independent replication.

| Target | Input | Test units | Legitimate comparison |
|---|---|---:|---|
| SCD pressure | 32 complex spectral traces after identical interventions | 5,000 paired simulations | Locked pressure panel |
| SCD image translation | Nominal ss32 BP, circle or segments | Same 5,000 simulations | Image models on the specified array and target |
| SWFD image translation | Nominal ss32 BP, semicircle or segments | Five people per array | Descriptive subject-level image results |

The [training signal audit](DEV523.md) found 64 active traces in the SCD
multisegment nominal ss32 **raw** field. In the main task these are decimated
to the same 32 receivers for every method. In the BP task the supplied
image is used as delivered. We cannot infer the exact transducer support of
a reconstruction solely by counting the nonzero columns of its sister raw
field. Never report both BP geometries as an exact 32-detector experiment.

## Public controls

* The original [split implementation](https://github.com/firatozdemir/oadat-evaluate/blob/200b7e905456d642c54d4fac48602b3166cc727a/src/utils.py)
  fixes 14,000/1,000/5,000 SCD objects and 8/1/5 SWFD participants.
  The [translation evaluator](https://github.com/firatozdemir/oadat-evaluate/blob/200b7e905456d642c54d4fac48602b3166cc727a/src/eval_translation.py)
  normalizes inputs and target images separately, retaining the model output
  as predicted. Its PSNR and SSIM use each prediction's own dynamic range.
  We additionally report a fixed range and count undefined values.
* The [native checkpoint implementation](https://github.com/firatozdemir/oadat-evaluate)
  has its own training history. A [retrained network](official.py) supplies
  a budget-controlled comparison. An independent deep residual control
  is included because the native model was weaker on [development](DEV533.md).
* The [PA OmniNet study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12284555/)
  has distinct train/validation/test proportions and subjects in its OADAT
  experiments. Its [SCD code](https://github.com/olivierstam4/PA_OmniNet/blob/2850c8554a794f7c00441285ea1bf2016246a835/train_PAOmniNet_OADATSCD.py)
  and [real-data evaluation](https://github.com/olivierstam4/PA_OmniNet/blob/2850c8554a794f7c00441285ea1bf2016246a835/test_PAOmniNet_OADAT.py)
  differ in context construction. We report two adaptations of the pinned
  architecture with source-only context pairs and declared budgets. These
  are single-seed controls outside the primary family, not an independent
  reproduction of its published score or of transfer without retraining.
* [Learned primal-dual](https://arxiv.org/abs/1707.06474),
  [MoDL](https://arxiv.org/abs/1712.02862) and
  [model-corrected learned primal-dual](https://arxiv.org/abs/2304.01963)
  motivate controlled iterative architectures. They are adapted to the
  calibrated operator and internal histories available here. Original
  implementations, full training schedules and hardware budgets vary.
  Their names describe the control design and are not claims about the
  published models at convergence. The direct non-geometric network
  receives the same retained spectrum, without a calibrated image operator.

## Prior work and what remains to demonstrate

* Joint image and receiver correction precedes this study, including
  [variable projection for uncertain transducer responses](https://pmc.ncbi.nlm.nih.gov/articles/PMC5886799/).
  [Sound-speed compensation](https://www.sciencedirect.com/science/article/pii/S2213597924000144)
  addresses another uncertainty model. We should not describe learning a
  sensor field as estimating a spatial speed distribution.
* [Blind gain and phase calibration](https://arxiv.org/abs/1512.07293)
  and [subspace clustering](https://www.cis.jhu.edu/~rvidal/publications/SPM-Tutorial-Final.pdf)
  have established theory. Whitening and a connectivity graph alone are
  not our contribution. Paired change extraction in training is easier
  than unknown-gain inference from an unpaired test measurement.
* [Union-of-subspaces sampling](https://arxiv.org/abs/0911.3514),
  [optimal recovery with observation errors](https://arxiv.org/abs/2004.00192)
  and [functional estimation on unions of convex models](https://arxiv.org/abs/1804.00355)
  provide relevant precedents. Our [finite-dimensional specialization](DEV561.md)
  distinguishes a contrast at an individual record from its worst-case
  counterpart. The exact deterministic interval applies to a specified
  linear experiment and known noise radius. The trained reconstructor has
  no such guarantee. An empirical selective-risk curve is a separate result.
* The testable contribution is to identify structured families of relative
  receiver change without family tags from controlled training pairs, route
  a single record among supported alternatives and change refinement
  bandwidth before full-history inversion. It requires a benefit over
  a comparable pooled-space method and established, well-trained same-input
  controls after calibration cost. Improvements concentrated on a training
  family only support a correspondingly narrow claim.

No search establishes the absence of another strong competitor. The
reporting standard is best within a named, disclosed comparison for a
specified target, acquisition operator, data split and training budget.
