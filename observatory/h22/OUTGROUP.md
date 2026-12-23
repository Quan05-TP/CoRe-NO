# Two new sources with held-out dynamics

The [export](outgroup.py) adds 173 non-overlapping windows.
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
