# H52 · Independent replication and model capacity

Commit before reading the new trajectories. We checked identifiers,
availability, shapes and time coordinates. All H50, H51 panels and earlier
results are development data for this experiment. Freeze **H50 Lift**,
including the eight previously fitted states at each budget. Do not select
H51, refit Lift, alter its gain, or choose a method using the new outcomes.
The public generators belong to known families. Newly reserved trajectories
and withheld simulator parameters test transfer within and across sources.
These are sparse reconstructions on public data, with a different task and
information budget from supervised leaderboard results.

## Held measurements

1. Use the published pressure of The Well [inclusions](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions)
   train chunk 27 (99 histories) and [discontinuous](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous)
   train chunk 11 (100 histories), CC BY 4.0. Pin revisions from
   [H15](../observatory/h15/acoustic.py). Both are outside the H25
   [selection](../continuum25/scatter.py) and its 4700 earlier identifiers.
   Use every trajectory, frames 46 through 52, three five-frame windows.
   Four centers at Cartesian products of 64 and 192, point strides 1, 3, 6.
   Keep the two media separate. Cluster by trajectory. Use common
   resampled index weights for IDs 0 through 98 across media for a
   sensitivity check. Include discontinuous ID 99 in its marginal result.
2. Use the [conditional PDEArena flow](https://huggingface.co/datasets/pdearena/NavierStokes-2D-conditoned)
   at the [H18 revision](../observatory/h18/smoke.py), test trajectories
   24 through 31 in all 19 files. H18 used 0 through 7. Check initial hashes
   against 152 H18 cases and 200 H32 cases. Use scalar smoke density,
   frames 27 through 33, three windows, centers at products of 32 and 96,
   strides 1, 2, 3. Cluster by forcing file. The 152 draws test buoyant
   transport. Smoke density is not a temperature measurement.
3. Independently generate thermal convection in a 2D horizontally periodic
   Boussinesq layer, stress-free isothermal top and bottom. Use a
   Fourier pseudospectral solver on the doubled domain with odd thermal
   anomaly and vorticity, 2/3 truncation and explicit RK4. Use 24
   independent perturbations comprising three Prandtl numbers (0.7, 1,
   4) by four Rayleigh numbers (20000, 50000, 100000, 200000) by two
   seeds. Five frames per window ending at 10, 15, 20 free-fall units,
   at temporal pitches 0.05, 0.25 and 1.0. Use 96 sites along a two-unit
   width and 48 over the open vertical interval with an extra endpoint
   at the upper wall. Use x centers at indices 12, 36, 60, 84 and z
   centers 20 and 28. Wrap x periodically. Point strides 1, 2. Measure
   total temperature. Group the two initializations by parameter pair.
   Report grid refinement for the same start at the smallest and largest
   Rayleigh number for Pr=1. Keep every window. Report numerical checks
   and limit claims if coarse fields differ materially. This is an
   authored stress test, separate from the two public sources above.

## Decision and computation

Keep [H50](../interior50/PLAN.md) observation and target definitions. The
four primary panels are the two pressure media, conditional smoke and
the thermal simulator. Each prediction sees the same three times and
25 point measurements on Cross. All 16 target sites are in the center
of the same 10-by-10 hole, absent from the inputs. The primary endpoint
is the signed increment at zero delay, with the two forecasts separate.
Use a common bank of 2,150,400 synthetic records and exactly the H50
paired seed streams for additional controls. Do not learn from any
target field. Keep all 31 original same-information competitors, add
size-matched odd and unrestricted networks with and without an explicit
coordinate trunk, a generic gated network and nonmultiplicative and
energy-only controls. Also compare against all original ablations.

Require a positive improvement over the strongest expanded reference
at both 16,384 steps and the last eligible checkpoint within 135 s,
all eight seed gains positive and both 95% paired bootstrap lower
limits positive on **each** panel to claim general replication. Use
mean 16-site RMS divided by the mean RMS for zero change. Resample
seeds and physical units, 10,000 draws, reselect the leader in every
draw. Report pointwise intervals and failures. Report the mean of
the two pressure panels as one source and weight each source equally
for a descriptive average. No cherry picking of seeds, strides, or
hypotheses. Do not equate a matched time limit with equal FLOPs.
Time the plain deployment paths separately. Keep historical outcomes
distinct from these confirmation endpoints.
