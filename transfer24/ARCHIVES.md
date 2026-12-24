# Independent archive contract

Written before extracting the first complete trajectory from these
archives. This follows [the H21 result](../observatory/h21/OUTCOME.md).
The separate locked H22 and H23 trials are unaffected. Use no
evaluation answers from any of those two active experiments here.

All episodes use the [same geometry](../observatory/h22/geometry.json),
time indices and signed +2 minus +1 center increment as [before](../observatory/h22/PROTOCOL.md).
The archive is unavailable to the model, as are the equation,
any measurement inside the 10 by 10 hole, frame duration in physical
units, velocity, true parameters and all sibling trajectories.
A trajectory contributes exactly 75 costed scalar readings to a
decision. No sharing of readings among episodes. Use only the
first 16 to select an array. Disjoint temporal windows from one
simulation are a single resampling cluster.

## Fresh inputs

* [Kontolati, Zenodo 15276384](https://zenodo.org/records/15276384),
  Rayleigh-Bénard buoyancy data used with [Latent DeepONet](https://github.com/katiana22/latent-deeponet).
  Use all four numbered 200-example parts. The outer archive has
  length 9,914,248,906 bytes. Its published MD5 is
  f51519b9f2ba7f44f020ee2fcaf54040. Start from part zero, read
  through all four sequentially when available. If download is
  interrupted, resume the verified ranges. A run on fewer parts
  must explicitly name the completed indices and remain preliminary.
  Keep the full start and saved initial-frame hashes. Detect
  duplicates across parts. Use the generator's Fourier x and
  Chebyshev z grids, 128 by 128. Confirm the axis of the hot plate.
  Use frame cutoffs 17, 42, 67 and 92 for every simulation. This
  tests a new public distribution over disturbances with familiar
  governing physics. It is not a claim of an unseen equation.
* [ZEBRA out-of-distribution waves](https://huggingface.co/datasets/sogeeking/wave_ood).
  Use the single val.h5 archive, revision 6f7241270d6ffbc489769419e9b32f0843f560f2.
  Require SHA-256 d35fb378b897061748db560098151e67612633cb0a7b7ea6bc6605b6a5578b25.
  Use all rows, same channel zero and cutoff 27 as [Damped](../observatory/h21/DAMPED.md).
  Record actual parameter clusters and compare initial hashes against all 1,200
  test trajectories used previously. The release label OOD refers to
  the original task. It does not guarantee a new equation.
* [ZEBRA validation](https://huggingface.co/datasets/sogeeking/wave),
  val.h5 archive at the same pinned revision as Damped. SHA-256
  9c31a3d373b08e9acf3d21bea66ad521d9c4a0897d50fa180480f99a3322fc15.
  Exclude the first whole parameter cluster containing row zero
  previously used for channel verification. Retain the rest for
  within-family comparison, with the same channel and cutoff.
* [Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer)
  and [Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss).
  Use global indices 9492 through 9731 in each archive, lower
  than the [H23 range](../assay23/RESERVE.md), with the [original
  readout](../observatory/h19/DATA.md). Compare exact initial hashes
  with all archival starts used earlier. These are fresh draws of
  known generators from the public training split.

Any exact overlap in initial fields, settings or observed traces will
be disclosed. Drop an overlapping **whole cluster** from the later
archive when initial fields match. Process historical cases first,
then the OOD set, then the ZEBRA validation set. Prior use of a
parameter setting alone is not an overlap of starts. Keep such cases.
If no new trajectories remain, report the data as a linked stress
condition only. Repeated measurements of an identical state with
different hidden parameters are valuable for identifiability analysis,
but cannot count as independent new starts. Keep all masks, low-amplitude
examples and failures regardless of a model's performance.

The collector may check schema, integrity, axis conventions, initial and
exterior data. It only writes the hidden increments to the curator
store, which is outside the repository and separate from the shuffled
blind table. Never import the collector to train a model.
