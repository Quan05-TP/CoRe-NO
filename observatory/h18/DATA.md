# H18 prospective archives

This is a custom sparse inverse problem. Mesh shape, order of observation,
pilot, walls of the withheld block and endpoint match [H17](../h17/PROTOCOL.md).
All predictions have exactly 75 exterior scalars, including the 16-value
pilot, per query. No central observation at any time. A sample identifier,
simulator flag, governing parameters and physical time interval are not
model inputs. Only the frame index and the layout give time information.
External variation, dimensions, orientation, finite values and cadence
were inspected as pretraining diagnostics. No response statistics were
used to define the test. The target is a signed increment on the 4×4
center of the missing 10×10 part of a 20×20 field. All scripts live
under observatory/h18 unless linked elsewhere.

## Which populations are new?

- [The Well acoustic scattering](https://polymathic-ai.org/the_well/datasets/acoustic_scattering_inclusions/)
  contributes three media. Take 100 episodes per file, inclusions training
  shards 22 and 23, discontinuous 6 and 7, maze 8 and 9. All 600 initial
  pressure hashes are disjoint from 2,024 earlier starts. These are
  custom held files of familiar simulators. Use frame 50 and the same
  irregular temporal plans for all three media. Use the actual times
  2/101 and 4/201 per frame for interpretation. The solver is hidden
  from the reader.
- [Dedalus forcing](https://huggingface.co/datasets/ajthor/rayleigh-benard-pi-dedalus)
  uses 200 new lower boundary parameter settings from training shards
  160 through 199. Every driver is disjoint from 240 earlier settings.
  Conductive start and solver are shared. At the frame-26 cutoff,
  forecast the change from frame 27 to 28. This tests new forcing with a
  known simulation family under frame-index clocks.
- [Three-dimensional convection](https://huggingface.co/datasets/tmarkmann/dataset-rbc-fno)
  uses all 20 volumes from the official 3D test file at Ra 2500 and
  frame 500. Temperature is channel zero in the tensor identified by the
  conductive profile. We validate it at initialization across all 20
  starts against the theoretical value at every height within 0.012.
  The dataset card puts temperature fourth. The actual conductive
  profile agrees with the first mean 0.5 and three zero velocity means
  in the [authors' 3D normalization code](https://github.com/HammerLabML/RBC-FNO-Surrogate/blob/main/src/rbc_fno_surrogate/data/datamodule_3d.py).
  The authors' [Field3D enumeration](https://github.com/HammerLabML/RBC-FNO-Surrogate/blob/main/src/rbc_fno_surrogate/data/dataset.py)
  explicitly assigns T to zero. The test file attributes are dt=0.5,
  timesteps=500, steps=1000 and the archive has 1,000 frames. The card
  lists dt=0.01. The mapping from integrator steps to saved frames has
  not been independently verified. Report phase in archive frames only.
  No field identifier, time scale or Rayleigh value enters inference.
  Record these discrepancies before scoring. Use four parallel
  vertical sections and two disjoint horizontal half-periods each.
  The query sees one section at a time. There are 160 observations in
  20 clusters, with a shared Rayleigh number. This setting tests
  projection of 3D dynamics to a plane, without observations along the
  third axis. Previous 2D training examples are not new 3D starts.

- [Conditional buoyant transport in PDEArena](https://huggingface.co/datasets/pdearena/NavierStokes-2D-conditoned)
  uses the first eight smoke trajectories of each of 19 official test
  files. Observe the density channel called u, as in the
  [generator](https://github.com/pdearena/pdearena/blob/main/pdedatagen/navier_stokes.py).
  Use frame 32. Cluster the 152 trajectories by the 19 buoyancy settings.
  Smoke density is a separate scalar response. It is excluded from
  the thermal mean and reported as another transfer problem.

## Verification

Use the [curator](cohort.py) for input checks and [separate script](interior.py)
for diagnostic fields. Read only the needed byte ranges of the original
archives. Record per-range hashes, array shapes, time order and archive
pins. These checks cannot certify the checksum of an unrequested range.
On the curator, assemble the anonymous design and six consecutive
interior changes using

~~~sh
python -Bm observatory.h18.pressure ROOT 3
python -Bm observatory.h18.forced ROOT H16_CURATOR 2
python -Bm observatory.h18.volume ROOT 2
python -Bm observatory.h18.smoke ROOT 3
python -Bm observatory.h18.cohort ROOT H14_CURATOR H15_CURATOR H16_CURATOR H17_CURATOR
for family in materials forced volume smoke
do
    python -Bm observatory.h18.interior ROOT "$family" 2
done
~~~

|Record|SHA-256|
|---|---|
|Blind manifest|3fa87c5dc115bf7b40a0a3051116ae4f978109555b55c59d9301a1d4b151f3d8|
|Pressure fields|c15b73e4eba3b10063e6bf9c6692143c2db8d98c7e6015b41d21ec7aa821f9f5|
|Forced fields|44f44d0109e10fa03a7b03df9caa42049e0cd8de9ae68d8810daa1b598757f1b|
|Volume fields|8b2a0586237ed34eb7333d3642e7757556ee8528b02eb71a91189c9a550ed2c4|
|Smoke fields|c8a6b6e73fe771566576acf6106a07c1cdca207332ea17a9c6d9a71b12d471bb|
