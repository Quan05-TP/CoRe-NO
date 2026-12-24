# Single-trajectory thermal stress test

Add the filtered high-Rayleigh DNS in [Sagy Ephrati's archive](https://zenodo.org/records/13353273)
(CC BY 4.0, [paper](https://arxiv.org/abs/2408.14838)). Read only the
temperature array in the solver ZIP as data. The reference array header
specifies 33 vertical nodes, 64 horizontal positions and 8,040 snapshots.
The accompanying grid and solution source specify the vertical wall grid,
the 2 to 1 aspect and the temperature orientation. Do not infer individual
physical sample times from the time step of a different solver. No
downloaded source is executed.

Keep the first and last plate orientation. Average disjoint integer
bins of the 64 by 33 native index rectangle on 20 by 20 logical cells
using the bin of the center of each index. Each native value contributes
to exactly one cell. The physical vertical support is nonuniform, as it
is in the archived array. This convention avoids interpolation between
exterior and interior values or inventing additional distinct sensors.
Under the specified hyperbolic tangent grid with deformation parameter
3.5, the hole is physically much taller than half the domain.
This change in physical geometry and severe turbulence make this a
distinct transfer stress. Do not use wall stretching or a panel label
to select the reader.

Use all consecutive, non-overlapping 15-frame windows starting at
0, 15, ..., 8025. Each window has 13 permissible history indices
and two future frames. Predict the same central change as in
[the main contract](RESERVE.md). Validate sequence order using the
unmasked exterior only. If the sequence has gaps or restarts,
keep all windows and report checks by time block, including any
discontinuities. Report exactly one trajectory and 536 windows,
with **no** independent-start inference, no pooling with the
condition grid and no statistical win claim. Predictions precede
opening the reference. The intervention tests use other data.
