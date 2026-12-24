# Testing transport under an unknown reporting convention

## Locked before constructing the test arrays

Use the common [Thermal1Now mask](../continuum25/arrays.json), the seven
frames and [disjoint binning rule](../horizon27/RESERVE.md) of H27.
Use one layout for every source and every method. Exactly 75 measured
scalars through time zero, no hidden block at any time. Predict the
increment from step +1 to +2 of the same scalar, in the central 4 by 4.
All fields are oriented by the following instructions and expressed in
native units. No metadata, other cases, unit, derived timestamp or other
component enters a model. No optimization or calibration on test data.

H25 is still training at registration. H26 and H27 are queued. None of
these challenge scores has been observed. Repository metadata, archive
directories, measurement support, time labels and original grid code have
been consulted. One complete compressed 6 MB test file is already on
disk. Only MAT variable names, sizes and time stamps have been read from
it. Experimental ZIP central directories and headers can contain bytes
from the last file. We did not inspect or select fields or outcomes.

## Wave panels

1. [Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer)
   and [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss).
   Reserve global indices 8244 through 8627 inclusive from each last
   shard. Use the same final interval as [H26](../response26/RESERVE.md).
   Verify disjoint initial fields against the 4024 earlier receipts and
   across collections. Only the scalar pressure is observed.
2. [FM4PDE](https://huggingface.co/datasets/XifengZhang/FM4PDE-pde-data/tree/f5407e93f3fcfef4dc569dee42996701f9ab55e4/wave).
   Use the following 48 storage chunks of the periodic test file on
   revision f5407e93f3fcfef4dc569dee42996701f9ab55e4. Starts 528 through
   1055 inclusive, frames 4 through 10. Verify first-field hashes.
3. [The Well](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze).
   Use all 200 pressure starts of train chunks 5 and 10. Same revision
   and frames 46 through 52 as H27. These are held out by this study,
   not the official test split. No case from either archive is used
   to train a model in this trial.

These are new cases in known collections. Report them separately, including
the periodic and scattering shift. Two distinct pressure archives generated
by the same benchmark are not an extra independent physical law.

## New sources of thermal motion

* **DEIM**. [Farazmand's test set](https://zenodo.org/records/15832023),
  CC BY 4.0, [original coordinates and reshape](https://github.com/mfarazmand/S-DEIM/blob/f5482195442aff28f499d1aee47f4fd8c1bb5495/input_RBC.m).
  Use raw X_te, in original horizontal x and vertical y order, reshape
  each column as 33 by 129 in MATLAB and transpose. Average samples into
  nearest disjoint bins by their coordinates, including wall values and
  the right endpoint in the last bin. Use the full width [0,4] and
  height [0,1]. Step .5, take 28 disjoint seven-frame windows starting
  at 0, 7, ..., 189. One trajectory. Never use POD or training files.
  This tests zero-shot transfer to a dataset used for sparse state
  estimation. It does not reproduce or compare the original task.
* **PIV**. [Valori, ConvExt](https://zenodo.org/records/22695255),
  CC BY 4.0, [experimental description](https://doi.org/10.1103/PhysRevResearch.4.023180).
  All five stereoscopic experiments. Use only the fifth column W
  (vertical velocity) as the observed and reconstructed scalar in
  the horizontal plane. Use the MATLAB script's spatial dimensions,
  column-major reshape, x first, y second, crop and record order.
  For the four smaller grids use x indices 2 to 79 and y indices 1 to
  66 (MATLAB inclusive). For the largest use x 1 to 106, y 1 to 88.
  Use uniform binning of the remaining sample centers, keep literal
  measurements including zeros. Mark any invalid or nonfinite panel.
  In each run use windows starting at one-based B00001 + 156 j for
  j from 0 to 63 and ending six snapshots later. Report the five
  individual run results as well as their equal-weight mean.
  The 1p1e5 file is named 1p5e5 in the accompanying text. Identify
  it by the file label and leave its precise Rayleigh number unresolved.
  This is an additional transfer test to another physical quantity,
  not five more independent physical systems or a temperature estimate.

## Information and units

Show every panel at native scale. Also repeat each forecast with no
label access under a common unknown offset (+.5) and under x/10+.21.
Undo the known multiplicative conversion on **outputs in the evaluator**
only. No method is given a conversion factor. Keep all reference models,
including strong control variants using the very same input normalization
as the proposed estimator. Shifted rows do not add independent evidence.
H25, H26 and H27 retain their own registered analyses. Publish a separate
decision document fixing H28 candidates and tests before scoring.
Report missing panels or corrupt measurements. No substitution, choice of
test case by amplitude, tuning after reveal or hidden evaluation success
criterion. Public repository contents exclude source fields and weights.
