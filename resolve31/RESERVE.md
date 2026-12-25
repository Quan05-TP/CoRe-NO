# Prospective stress tests for extrapolation from the exterior

H28 is public. H29 is fitting, H30 is queued. Their scores and labels
are unavailable during this reservation. The [H30 synthetic stress
test](../escape30/development/README.md) is known. Data cards,
release metadata, coordinates, file layouts and source wavelet metadata
have been inspected. The tests below are disjoint from H30 by run/file.
A fresh window is not necessarily a fresh physical law.

Use the 75-scalar Thermal1Now design through frame 4. No current or
earlier sample in the central 10 by 10 square. Predict the signed change
from frame 5 to 6 on its central 4 by 4. No medium, clock, position,
field identifier, parameters, reference solution, other window, or
inference-time tuning on the target population. Project fields using
disjoint uniform bins on the native axes unless otherwise specified.
Keep every planned observation including near-static intervals.
Store targets separately and commit forecasts before release.

### New providers and physical settings

* [Dispersive silicon FDTD](https://huggingface.co/datasets/ZooBeasts/fdtd-2d-silicon-air-hole-scattering/tree/27b19aed0893b226038f73c1f2c6b87e0e933e53),
  CC BY 4.0. First 96 of the publisher's 300 validation devices after
  Python Random(42) shuffles indices 0 to 1499. Use Ez in native y,x
  order, all 90 by 160 cells. Origins 96, 152 and 210, strides 2 and 5
  saved frames. No permittivity or transmission monitor. Record geometry
  hashes and group replicas of one layout. A new wave physics test,
  **not acoustics**.
* [The Well turbulent radiative layer 2D](https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D/tree/2ee7756575ff6f90981d0308cbcb6a2ab5995bdc).
  Use all nine cooling times in each of test and valid. Each is one
  trajectory. Use the thermal proxy pressure/density computed per cell,
  never the two channels separately. Orient as native x,y. Take the
  middle 128 by 128 of 128 by 384 at origins 24, 52, 84, strides 1
  and 4. Group by cooling condition and check for shared perturbations.
  This is compressible mixing with cooling, **not Rayleigh–Bénard**.
* [TurMix3D Rayleigh–Taylor](https://huggingface.co/datasets/pmukhop/rti-dataset-boussinesq/tree/076f4327d853be604c83b17132e185aaf971ecbe),
  MIT. All five runs across test, train and valid as holdouts, effective
  resolution 128³. For density (= normalized concentration in this
  release), take x=16,48,80,112 and use y,z as the spatial plane.
  Origins 24, 52 and 84, strides 1 and 3. Five clusters only.
  This tests buoyancy-driven motion, not temperature measurement.

### New simulations of sound in separate public velocity models

Use [Shaowen Wang's archive](https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/tree/f1268a05f187e3ada377c554bc5e63df010835db).
SEG/EAGE Overthrust, Marmousi2 P speed and Viking Graben derived initial
velocity are CC BY 4.0. Resample scalar speed by linear interpolation
to 10 m. Use twelve evenly spaced horizontal source positions from 20%
through 80% of the medium. Overthrust sections at y=100,300,500,700.
Use the same scalar finite-difference solver as [the development
test](../escape30/soundcheck.py) with a 368 × 304 local box beneath
the source. Vary the pulse upper edge across 6, 12 and 25 Hz. Origins
840 and 924 ms, stride 42 ms. View widths 120 and 200 cells centered
at x of the shot and depth 144 cells. These are **our own simulations
on external models**. They test transfer of a forward approximation.
Only three parent models, even with many shots, sections and frequencies.
Report each parent and each shift. No training, tuning or solver choice
on the generated fields. Check wave solver stability and document any
required finer internal time step before proceeding.

### New cases from previous families

* [SubsurfaceGen](https://huggingface.co/datasets/subsurfacegen/field-scale-dataset/tree/c612dc2255f6dc4a139bb667f12eaaedf61a8d3d).
  For each of 41 underlying models, choose the first two train slices in
  ascending slice ID separated by at least 60 indices in a common
  orientation from any H29/H30 selection and each other. Use 3–6 and
  3–25 Hz with both widths as in H30, times 51,54,...,69. This stresses
  extrapolation to the highest frequency and changes the cutoff. Cluster
  by geology. Same geological models as H29/H30.
* [GeoSim](https://zenodo.org/records/24051319) by Liu et al.,
  CC BY 4.0. Reserve the entire normalized train files as holdouts.
  There are 97 plume1 and 103 plume2 trajectories. Use the same
  temperature interface as [H30](../escape30/MANTLE.md), with plume1
  origins 40,60,80 and plume2 origins 46,78,108. Physical time strides
  0.5,1.0,1.5 Myr. Verify the time bracketing at every origin. Group by
  simulation and separately check equality of initialization, exterior
  histories and clock records with H30.
* Repeat each of the [two PDEGym waves](../escape30/RESERVE.md) at
  global IDs 7316 through 7571 inclusive, and the periodic wave at
  chunks 192 through 215 inclusive. Verify initial hashes. These are
  guardrails on familiar waves. They cannot compensate for failure on
  a different physical system.

No model comparison is registered by this file. Fix that comparison
before evaluation. Report additional data or any failures separately.
No changes to H29 or H30. Raw data, target arrays and model weights
are not in this repository.
