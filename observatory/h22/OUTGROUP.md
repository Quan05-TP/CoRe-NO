# Three new sources with held-out dynamics

The [first export](outgroup.py) adds 173 non-overlapping windows and the second adds 130.
These panels are separate from the four [known generators](CROSSED.md).
The same no-interior task and the same two arrays are used here.
Predict the signed central 4 by 4 change from +1 to +2. No field on
the central 10 by 10 patch is accessible at any historical index.
No supervised adaptation, input-dependent choice of windows or
selection of successful runs. These are modified tasks. Published
scores under the archives' original tasks are not baselines here.

## Elastic surface motion

Use all 20 test files, sample30000.h5 through sample30019.h5,
from [Lehmann et al., MIFNO](https://huggingface.co/lehmannfa/MIFNO/tree/324e0b3cab4d93ca4895cbbca32e6af898f5f9d6/HEMEWS3D_S32_Z32_T320_fmax5_rot0_test),
derived from [HEMEW-S-3D](https://doi.org/10.57745/LAI6YU).
The [paper](https://arxiv.org/abs/2404.10115) describes the
three components measured on the surface in 3D elastodynamics.
Use only the **vertical** velocity in the supplied preprocessing
and units. Project the 32 by 32 array onto the 20 by 20 plane.
No geological field, source, horizontal component or sample identity
is used by the reader. This is spatial extrapolation on a surface,
with unobserved depth dynamics. There is no claim of prediction
at depth in the vertical coordinate.

Take cutoffs 64, 96, 128, 160, 192, 224, 256, 288 of 320 saved
frames. At .02 seconds per stored frame the 12-frame retrospective
range is .24 seconds. All eight windows of an event are one unit.
Use archive LFS SHA-256 for each file and verify unique hashes
of the combined geological field, source location and moment tensor.
Unique tuples need not imply independent geology. Data remain local
for research under the MIFNO model card's CC BY-NC 4.0 terms.

## High-Prandtl convection

Use [Mohammad Farazmand's Rayleigh–Bénard data](https://zenodo.org/records/15832023)
(CC BY 4.0), test file only. The
[paper](https://arxiv.org/abs/2410.15982) and
[reference script](https://github.com/mfarazmand/S-DEIM/blob/main/input_RBC.m)
specify temperature in a domain of aspect ratio four,
Ra = 100,000, Pr = 10. Reshape the MATLAB vectors in the supplied
order, verify plate temperatures and a half-unit time step.
Use the raw temperature and the plotting grid, without a
training-trajectory mean. Take cutoffs 12, 27, ..., 192. They
use 195 different frames from one trajectory. Report the 13
windows as **one** stress case without a confidence claim.

Projection on both sources uses overlap between native nearest-site
cells and target pixels. For each axis, no site contributing to a
coarse exterior strip is allowed on the opposite side of the
blind interval boundary. [Tests](tests_outgroup.py) verify disjoint
temporal blocks, projections and row permutation. The raw observations,
interior labels and input files are not distributed here.

|File|SHA-256|
|---|---|
|Cohort|929c372f75ad1d1eb26b02dbf4ea62ac85d452258403a289881cefe3810c89cf|
|Exterior table|be402bdb73e29546ea98c2949a99dfd8e471fe22683d945f08a1aa499161c89e|
|Manifest|29213ec518da609117ec465b586aefbfcbbc78cc65b5d3815c88412923949463|

~~~sh
python -Bm observatory.h22.outgroup collect RAW
python -Bm observatory.h22.outgroup release RAW SEALED BLIND
python -Bm unittest observatory.h22.tests_outgroup
~~~


## Turbulent convection with ten seeds

The third source is [John et al.](https://arxiv.org/html/2607.02088v1#S3.SS1),
Ra = 10,000,000 and Pr = 1, with 10 simulations and 200 snapshots per
simulation. The [data](https://huggingface.co/datasets/chelseajohn/FNO-RBC2D_paper_artefacts)
at revision e8a9941a8287fb136501be704fbfd5d7d67a2318 are used under
the listed Apache 2.0 license. The original FNO training and evaluation
use these simulations. Our study uses all ten as held out from our
simulators. No associated pretrained weights, increments, velocity
or pressure enter this trial.

Read the first HDF5 member, dataset_256x64_Ra1e7_dt1e-2_update.h5,
and use only the ordered **inputs**. Adjacent inputs are .5 time units
apart, 500 internal integration steps. Do not treat the .01 update
interval or the .001 integrator step as a snapshot interval.
The [producer](https://github.com/Parallel-in-Time/cfno/blob/main/cfno/data/preprocessing.py)
groups inputs by simulation, with [buoyancy](https://github.com/Parallel-in-Time/cfno/blob/main/cfno/simulation/post.py)
at index 2. Source blob identifiers are
7c07400fc5d4008a636a8fce21ef7dc9afb48a73 and
7997803e41b1d262fbbfdbdfecd6d5d3fe25e9d7.
[Reader and checks](turbulent.py) verify shape, spacing, unique
starts, plate consistency and temporal continuity outside the missing
block. On all ten starts adjacent RMS changes in the fixed exterior
strip are smaller than at lag 71 with wraparound, and smaller than
with the next trajectory at equal times. Maximum deviations of the
first and last Chebyshev nodes from the prescribed plates are
.00708 and .00720. Neither of these tests certifies independence.
Clip the end cells at the domain limits and apply nearest-site
quadrature with the same blind-boundary exclusions as above.

Use frame indices 12, 27, ..., 192 as cutoffs, 13 disjoint windows
per simulation, grouping each simulation into one resampling unit.
Use 130 queries in the primary contest. This third main thermal
condition gives equal numbers of thermal and wave panels, counting
the elastic panel in the wave family. The single-run stress panel
is reported separately. A [pinned prefix](thermalprefix.json) is
enough to reproduce all the inputs. A partial read cannot verify
the full archive checksum.

|Artifact|SHA-256|
|---|---|
|HDF5 input prefix|cf8bb934757569e5673851098a2bfd2c6fd99303f8fdda7b13659b993b331e83|
|Cohort|f5e01b75de438d61c075e9397a829b7c23be03ba928a9370c43572a9b990da61|
|Exterior table|6cf4ae84cb5e6ef5dca760878ed16bb587442c2e1b94f0a3741cc1185418dbd9|
|Manifest|8d6235170a6a86444102875b0288576c2356074d44ff5dcd12eb3f66c88e0f8b|
|1,231-row shuffled float32 release|096c7190a1ddac3716b2d1e6316f1877ce95bb47b4e14c59735de03e6b0735f1|

~~~sh
python -Bm observatory.h22.turbulent collect TURBULENT 3
python -Bm observatory.h22.turbulent release TURBULENT SEALED BLIND
~~~
