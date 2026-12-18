# Exterior observations and unobserved response

This specification was written after exploratory validation and before any test scoring.
The code uses a custom spatial mask and a new task on each archive.
These are not scores on the native forward-model leaderboards.

## Primary question

With no center measurement on the query, can one rule estimate the missing response
under unknown forcing, coefficients, initial state and trajectory identity? Exterior
cells are measurements of the surrounding field, not necessarily boundary conditions,
causal drivers or independent sensors. No model receives PDE parameters, oracle masks
derived from the response, trajectory ID, month or a simulator. Hidden state can be
non-identifiable. Classical inverse methods can still exploit priors under these conditions.

* The main test fits each model on other objects of the same task. It uses 75 fixed
  exterior measurements. We also evaluate the dense 300-cell exterior. Models see
  exactly the same cell averages, coordinates implied by array ordering, binary sensor
  mask and a redundant copy of the mask. Training labels are available on other objects.
* A harder transfer test removes the entire target family before fitting. A model is
  trained on a balanced set of source tasks. One family is atmospheric and ocean
  fields together. No target training moments, validation labels or peer test examples
  are used. Only the query's exterior mean and standard deviation set the target units.
  The climate variables jointly account for half the training objects when they are
  sources. That source weighting differs from the equal-family evaluation.
* Separate follow-up probes use exterior buoyancy to estimate interior vertical velocity,
  and present exterior pressure to estimate future interior pressure. The probes reuse
  trajectories and do not enlarge the independent family count. No velocity enters the buoyancy inputs. No future frame or center
  reading enters the pressure inputs. Probe forecasts and their
  cross-object contrasts are scored separately.

All inputs map to 20 by 20 index grids, with center rows and columns [5, 15) withheld.
Non-overlapping native cells are averaged. The solid is a registered point sample.
Neither physical area weighting nor deployment on a new resolution is tested.
The target has 100 cells. The secondary layout and the transfer test share targets
with the primary layout. Comparisons across layouts are descriptive.

## Data and splits

|Family and source|Quantity and split rule|Train / validation / test|
|---|---|---|
|[NCEP/NCAR](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html)|AIR and MSLP monthly surface air temperature and mean sea-level pressure|288 / 96 / 120 each|
|[ERSST v5](https://www.ncei.noaa.gov/products/extended-reconstructed-sst)|SST monthly sea-surface temperature|288 / 96 / 120|
|[Geo-FNO elasticity](https://github.com/neuraloperator/Geo-FNO/blob/main/elasticity/elas_geofno_v2.py)|Solid scalar stress in material coordinates, indices 0–767, 768–895 and 1800–1999|768 / 128 / 200|
|[The Well acoustic scattering](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions)|Acoustic pressure at index 50, subsets of the released splits|256 / 64 / 128|
|[The Well Rayleigh–Bénard](https://polymathic-ai.org/the_well/datasets/rayleigh_benard/)|RB buoyancy at index 100, subsets of released splits|256 / 64 / 128|
|[PDEBench](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-2986)|CFD pressure at index 10, disjoint trajectories hash-selected from one official training file|768 / 128 / 256|

Climate splits use 1979–2002, 2005–2012 and 2015–2024 with two unused years
between periods. Reanalysis products and reconstructed SST may already include
smoothing and data assimilation. The climate tasks count as one family. The Well
and CFD use one frame per trajectory. Rayleigh and Prandtl conditions can recur.
The elasticity center is a patch of material after geometric unwrapping, not the
void in the original mesh. Registration uses mesh geometry and never stress values.

## Frozen comparison

The primary method is Resolve. Controls are Mean, Harmonic, Ridge, Gaussian KRR,
stationary GP, gappy POD, UNet, FNO, DeepONet and MLP. Use all ten for the
per-task external minimum, including whichever control is strongest on the test set.
This is a retrospective hurdle, not a deployable selector. Also report the minimum
including the project ablations Single, NoScreen, NoSpace and Uniform whenever run.
No test labels are used to select a method or change training.

Each fit receives a 90 s single-A800 cap. Neural models use 2,048 AdamW steps,
batch size 64, the same minibatch schedule within a task and eight checkpoint
evaluations. Analytical estimators include their internal model selection in the cap.
The cap excludes serialization, public data preparation and separately timed inference.
Hardware time, parameter counts, search spaces and FLOPs are not identical. Repeated
deterministic controls do not constitute independent evidence. Seeds are 17, 41, 61,
83, 107, 131, 151 and 181. Earlier short development runs are excluded.

The in-domain climate development splits respect years. Internal training folds for
the in-domain estimators use objects. For whole-family transfer there are 256 objects
per source, 224 for fitting and 32 for validation. Source climate series use the same
months within eight disjoint three-year blocks, with 2000–2002 reserved for validation.
The remaining seven blocks are kept intact for internal cross-validation as well.

## Decision rule

Compute per-object physical RMSE before averaging. Divide the method's mean error
by the smallest external mean on the same task. Average the three climate ratios
and then average the five family ratios. Ratios below one favor Resolve. Report
separate task results, actual cost and the secondary error on signed field differences
between disjoint pairs. For climate, compare the same month in adjacent years.
These pairs describe differences between objects and do not identify causal effects.

Use 10,000 paired bootstrap replicates. Average seeds within object before the
primary resampling. Synchronize climate years, also check two-year blocks, and
reselect the best external control for every draw. Report crossed seed resampling
and leave-one-family-out sensitivity. Call a task or family **stable** only when
all eight seed ratios and the upper bounds of all three 95% intervals are below
one. Report sparse and dense layouts separately, and count their intersection.
These pointwise sensitivity intervals condition on the chosen families. Fixed-control
simultaneous comparisons are reported separately. Only five two-year blocks exist.
A cross-family transfer claim requires evidence in the actual family holdout.

Forecast receipts bind all public inputs and predictions before scoring. The
calibration diagnostic freezes validation-only error radii for the in-domain tasks.
Eight validation years cannot yield a finite distribution-free 90% annual maximum
radius. A finite 8/9 sensitivity calculation is secondary. Dependence and model
development on validation data can invalidate exchangeability.


## Supplementary comparisons specified before opening scores

The earlier adaptive separable kernel is added alongside the ten controls, using
the same registered grid points and channel zero. For transfer, the same four
project ablations are added on the same source blocks. Report the strongest
of all 15 alternatives, the expanded external minimum over 11 controls, and
the adaptive kernel itself separately from the original ten. Probe results use
the three tasks with equal weight. Their center targets are vertical velocity at
index 100 from exterior buoyancy at 100, acoustic pressure at 60 from pressure
at 50, and CFD pressure at 13 from pressure at 10. The strength of claims on
these related trajectories cannot be increased by pooling them with the primary tasks.
