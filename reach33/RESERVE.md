# Horizontal transport in a growing convective layer

A separate diagnostic held out after inspecting H29, the H32 pilot and
the first three H33 fits. Keep it separate from the [H32 selection](../aperture32/RESERVE.md).
The archive description, authors' processing code and 128-byte NPY
headers have been inspected. No field used for method choice.

* [Heyder, Mellado and Schumacher](https://zenodo.org/records/8288788),
  CC BY 4.0, and [the methods paper](https://doi.org/10.1029/2023MS004012).
  Three horizontal levels in a dry convective boundary layer, z/h(t)
  equal to 0.2, 0.5 and 1.0. This is direct numerical simulation of
  atmospheric convection. Take buoyancy alone, channel 1 in the
  authors' renormalization code, without that subsequent renormalization,
  cropping or GAN augmentation. The original archive is already
  interpolated to a horizontal grid of 512 by 512. Channel 0, vertical
  velocity, is excluded. These heights move with the growing layer.
* The second index of each little-endian float64 array is the time
  index. The corresponding height array and physical timestamps are
  absent from the release. Use archive indices only. For all levels
  take seven consecutive frames from each start 490, 560, 630, 700,
  770, 840, 910 and 980. This fixes late starts independently of the
  amplitude, activity, correlation and recoverability of their fields.
* In each frame take sixteen disjoint 128-square patches in row-major
  order. Retain both the entire patch and its central 64-square.
  Use disjoint cell-center bins to obtain 20 by 20 in each case.
  Withhold the entire middle ten by ten in every input and all
  measurements after index 4. Give the same Thermal1Now set of
  75 exterior buoyancy scalars to all readers. Predict the signed
  increment at 6 minus 5 on the central four by four.
* There are 768 correlated windows from **one simulation**.
  Show all six combinations of level and width individually. Do not
  infer an independent-system confidence interval or pool the results
  with the H32 primary. Do not supply a level, width, start, system name,
  other view, current internal value, velocity, or physical time to a reader.
  Record byte ranges and hashes before committing model outputs. As with
  H32, method selection and prediction commitment must precede scoring.
