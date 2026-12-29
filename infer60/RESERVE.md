# H60 | Transfer to held-out dynamics under one observation budget

> **Archive correction.** The fourth stem hyp has diffusion metadata and shares 96 records with diff. Read the [pre-score investigation](LINEAGE.md) before interpreting the originally reserved table below. Keep the recorded addresses and all rows.

This is a prospective follow-up to [H53](../reach53/H53_ZH.md). No old outcome becomes a new test. We inspected archive and HDF5 metadata, the observation operator, and the earlier papers' code. Selection below precedes downloading the fields from these archives. Confirm transfer for these named equations and implementations only. Family names are known to the study designer. No training or tuning on those simulations, no governing coefficients or target-family IDs at inference. No target domain statistics, fitting across queries, or answer-dependent record replacement. One unknown record per call. Archive aliases and repeated initials must be reported. Any failure of a required archive leaves the test incomplete.

## Data to be held out

Use [PDE-Transformer APE2D full](https://huggingface.co/datasets/thuerey-group/pde-transformer-ape2d-full/tree/fa711d56a1a58705c3d8e889830b459fd92733f0) and [its archive convention](https://tum-pbs.github.io/pde-transformer/datasets/overview.html). Five independent equation panels, each on a periodic 256 by 256 grid of 30 ticks. Use zero-based simulations 472 to 599 inclusive and channel 0 throughout. The vector experiment uses the x component only. Select the first seven-frame block at frames 5 through 11 and the late one at 19 through 25 inclusive, preserving all three five-frame windows within each block. For each window use four centers from the Cartesian product of 64 and 192 at pitches 1 and 3, and center (128,128) at pitch 6. This is 54 views per record per gap. Record is the resampling unit, never a crop. Use per-equation equal weights within each budget and report early, late, pitch and distance breakdowns. Keep flat and hard cases. Record the first frame hash and check for shared starts within and across panels.

| Stem | Interpretation in the upstream simulator | Purpose |
|---|---|---|
| kdv | two-component Korteweg–de Vries | dispersion and nonlinear transport |
| ks | Kuramoto–Sivashinsky | competing scales and chaotic evolution |
| sh | Swift–Hohenberg | pattern formation |
| hyp | hyperdiffusion | fourth-order smoothing |
| fisher | Fisher–KPP | reaction front |

These are new target generators relative to H53. They can share numerics, phenomena and initial distributions. Historical source code search found no corresponding training datasets. Related scenarios, such as reaction diffusion and waves, have influenced H53. The tests do not establish universal generalization to every law.

**Independent source stress.** [PDEArena Maxwell-3D](https://huggingface.co/datasets/pdearena/Maxwell-3D/tree/945a09ca69064ecd588da832c783794dd852680e) has 32 cubical cells per dimension. The outside landmark of H53 would leave that grid, even at closer gaps. Do not manufacture pixels. Use native center (16,16), z slices 10,16,22 and the first component of test/d_field with all four available five-frame windows per record. Use all 25 records per file for the following 16 test shards, clustered by shard. Only gap 8, same 75 scalars. Relocate the one landmark and optional outside ray at magnitude 17.5 to 14.5, preserving sign. All other sites remain fixed. Audit uniqueness of every site-time triple. For the fixed-geometry readers this is an explicit map to nominal coordinates. Report the distortion and give a physical-coordinate kernel comparison. Keep this out of the primary average.

    126488 142303 144507 146442 153464 190839 19324 198210
    234661 239034 296623 305136 337593 350240 354548 373530

## Stages and metrics

Use [Gradient's six layouts](../reach53/aperture.py), 27 pilot and 48 additional exterior readings, last signed 4 by 4 increment with the latest readings synchronous. Unit tick length. No time, label or sensor outside the paid history. Gap 14 primary, 4 and 8 descriptive. For each panel sum per-window RMS errors on centered increments and divide by the sum of centered target RMS magnitudes. Guard uncentered error and separately test a flat response. No joint win if the upper 95% bound on the uncentered ratio exceeds 1.01. For each arm record paired time limits separately from paired optimizer updates. For adaptive sensing compare the identical frozen reader with fixed, learned and frequency-matched random designs. Require positive lower confidence bounds against matched random, strongest fixed design and strong competing learned policies for a policy victory. A matched-frequency comparison must be recomputed within resampled panels separately per seed. A gap to label-based hindsight is not evidence of attainable improvement.

Commit model and score rules before pilot use. On the supercomputer generate seals for the raw split, pilot decisions and then the complete set of predictions, in order, before scoring. Publish digests. Use eight paired seeds and 10,000 paired cluster draws (seed 606731). Compare the nominated reader under a common paid design with the strongest single competing method, and the stricter best other method per panel recomputed inside each draw. Require positive lower bounds on that strict macro gain in both budgets and simultaneous evidence on at least two equations for a shared reconstruction victory. Use a familywise adjustment over the five per-equation claims. Keep strong controls, negative results and every valid panel. These are internal process checks, not external blinding. No test-driven reruns.
