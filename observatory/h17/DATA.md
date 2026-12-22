# Independent comparison on pressure scatterers and a confined thermal cell

## Data and scope

Use [The Well](https://polymathic-ai.org/the_well/) by Polymathic AI
under CC BY 4.0. The [inclusion](https://polymathic-ai.org/the_well/datasets/acoustic_scattering_inclusions/),
[discontinuous interface](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous)
and [maze](https://polymathic-ai.org/the_well/datasets/acoustic_scattering_maze/)
problems all follow the acoustic system. Use 200 trajectories per problem,
public train files 20–21, 4–5, and 14–15, respectively. These are a
custom holdout. Pressure at 52 minus 51 is the endpoint, with a cutoff
at 50. Require distinct full-resolution pressure starts within the 600
and against the 1,424 available historical startup digests. Report the
two previously tested *types* of scattering separately from the harder
topological case. All three count as one physical system.

Use the [confined convection archive](https://huggingface.co/datasets/MohitAndSahu/Rayleigh_Benard_convection)
of Mohit and Sahu at revision
`c957223ce4a0e1661d155939c471ebbedb55ac24`. The numerical tool is
IncompressibleNavierStokes.jl. Use all 22 available Rayleigh/Prandtl
combinations over the archive's unbalanced design. The 22 non-overlapping
windows per run at indices 2050, 2850, …, 18850 are repeated measurements.
Count each run exactly once for inference, retaining all windows together.
The maximum number of independent run clusters is 22. The five Ra values
and five Pr values give additional sensitivity checks. No estimate here
can separate acquisition and initial-condition variability within a fixed
setting. Preserve chronological and run identities outside the query file.

Read the ZIP64 central directory and authenticate the first complete HDF5
member using its CRC and HDF5 structure. For requested frames read the
contiguous temperature field and timestamp by byte range. Verify file size,
shape, order, finite values, monotonically increasing timestamps, the two
prescribed plate temperatures and insulating side boundaries. A hash is
stored for each byte range. These partial reads do not verify a full-member
CRC for every frame. The saved timestamp can differ from the rounded
filename. Only frame indices are available to the predictor. The scalar
used is the saved temp array, with fixed lower and upper boundaries 1 and 0.
Delete both ghost layers and transpose to logical x,z. No per-window or
per-run target materials enter the learner.

## Endpoint and access

Use the [H16](../h16/README.md) coarse geometry with zero measurements
in the central square at any time. Discard interior native samples before
averaging exterior measurements. Use one of two scalar layouts, FourHybrid
or Thermal1Now, per trajectory. Each layout contains the same first 16
observations. The response consists of 16 cell means of the change from
one to two steps after the cutoff. Observation and response are saved
separately. Keep case identifiers away from the inference environment.
Run from the repository root with separate, private curator directories.

~~~bash
python -Bu -m observatory.h17.confined ROOT
python -Bu -m observatory.h17.confined ROOT 6
python -Bu -m observatory.h17.materials ROOT 4
python -Bu -m observatory.h17.cohort ROOT H14_CURATOR H15_CURATOR H16_CURATOR
~~~

The cohort builder halts on a duplicate, missing or corrupt input.
No outcome is required to make the query matrices. Only the anonymous
blind folder is transferred. Do not interpret these splits as an official
benchmark leaderboard or a holdout of the acoustic solver itself.
