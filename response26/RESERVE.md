# A second test of extrapolation through an unmeasured region

This supplement does **not** amend the ongoing [H25](../continuum25/DECISION.md)
evaluation. No model chosen on H25's challenges can enter it. The
training bank, both external layouts, information, precommitted
clocks and seed roster are shared. This page fixes the data before
assembling the exterior inputs. An additional protocol will commit
the candidate list, one nominee and the scoring code before looking
at the H25 challenges. Independent tests of signed intervention effects
will be reported separately.

Take the same 75 exterior scalar values over the history ending at
index zero. No value in the interior 10 by 10 block at **any** time
is available. Predict the signed central 4 by 4 change from +1 to +2
in the native supplied scalar. Retain the two-arm policy fixed in
[the primary trial](../continuum25/DECISION.md) and also report
individual fixed layouts for all readers. No other sample, system,
wall, unit, investigator metadata, reference time, sibling or internal
simulator variable at inference. All mechanisms are evaluated on the
same observed arrays. Reuse the H25 fitted models for comparisons,
without additional training. Training on H25 targets or adapting
to the distribution of anonymous challenge inputs is forbidden.

### New starts from established wave archives

Use the same [Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer)
and [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss)
files as [H25](../continuum25/RESERVE.md), global indices **8628–9011**
inclusive per archive. These 384 + 384 new queries must be disjoint
from the 3,256 earlier starts, including H25, in initial-field hashes.
Do not use any medium field. Use the same last 15 stored steps as the
preceding evaluation. These test new starts in known families with an
unseen realization of propagation, not a new PDE.

### A new thermal archive

Use [the square cell collection](https://huggingface.co/datasets/MohitAndSahu/Rayleigh_Benard_convection)
at revision c957223ce4a0e1661d155939c471ebbedb55ac24, MIT.
Use **all 22 ZIP files** in the dataset folder, one trajectory per
Rayleigh and Prandtl number combination. The individually available
loose files are not another sample. We checked the ZIP directories
and used the first initialization record of Ra 1e8, Pr 1 to verify
layout, temperature walls and precision. No window from any trajectory
was read when committing this test.

* Use 8 disjoint windows per trajectory. For j from 0 to 7 use
  15 consecutive samples with integer solver file indices
  2000 + 2200 j through 2014 + 2200 j. No exclusion or choice
  by target magnitude. Extract the actual HDF5 timestamp. Check
  chronology, record the uneven spacing and summarize clock drift.
  Use successive stored indices throughout. Do not interpolate in time.
* In the initialization check the scalar stored as temp has fixed
  plates at 1 and 0 even though described as a deviation on the data
  card. Require those outer values on every selected frame. Drop
  the two outermost rows and columns, transpose to put the warmer
  plate at the lower second coordinate, and bin the remaining 256 by
  256 positions by disjoint cell centers into 20 by 20 as for the
  [earlier scattering files](../continuum25/SCATTER.md). Store no
  velocity or pressure data. Verify offsets, CRC, recorded timestamps
  and finite temperature.
* This is a **fixed-design** transfer panel with repeated measurements.
  Report its complete mean, paired training seeds, by-condition risks,
  omitted-Rayleigh and omitted-Prandtl sensitivity and variation over
  time. Do not treat the 176 examples as 176 independent starts or
  claim a population guarantee from this grid. Its wall geometry,
  instrumentation, simulation and flow regime differ from the study
  prior. A success would not be a discovery of new governing equations.

Report any acquisition or timing issue and retain the original plan.
No redistribution of the archives. Store hash-based receipts and code.
The H25 and supplemental decisions and outcomes must remain separate.
