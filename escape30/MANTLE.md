# Independent convection under an unfamiliar momentum balance

Use [Liu et al., GeoSim](https://arxiv.org/abs/2611.04517) from the
[open Zenodo release](https://zenodo.org/records/24051319), CC BY 4.0.
This extension was fixed after reading file metadata, coordinate vectors
and time vectors. No thermal values, training examples, pressure,
velocity, density, viscosities or numerical outputs informed this choice.

* Use all 12 official plume1 and all 25 official plume2 test trajectories
  of the 128 by 128 normalized product, field tk. Each has 131 times. Read
  axes 2 and 3 as x and y, preserving their order. Check uniform spacing
  of each remapped axis before binning with the H29 spatial convention.
  Retain the provider's normalization throughout. It divides by a case
  constant shared between train and test. Neither constant is supplied
  to the reader. Both scalar shifts used in H29 also apply.
* Native time intervals vary across and within trajectories. For each
  trajectory fix three observation cutoffs at archive indices 44, 78 and
  115, and three physical step sizes 0.5, 1.0 and 1.5 Myr independently
  at every cutoff. Use seven frames from four steps before through two
  steps after. Piecewise linear interpolation separately per location,
  no extrapolation. Locate the origin at an archived state so that
  **every observation** draws on data at or before the origin. Do not
  deliver parameters, locations of the case, clocks, stage, or other
  histories in the model packet.
* 333 examples in all. Each block of nine belongs to a single simulation.
  Do not treat combinations, cells, or steps as new samples. Report each
  parameter group separately and show marginal sensitivity across all
  three strides and ages. Keep exact repeats, near-equilibria and failures
  in the raw RMSE. If the mean Hold error in a group is exactly zero,
  flag its normalized result as undefined. Report any shared start digests.
  Interpret comparisons conditionally on the given parameter designs
  and the common simulator. Distinct settings are not 37 physical laws.

This tests transport to coupled geodynamic convection. It is distinct
from the Rayleigh–Bénard trials, and must be reported with them rather
than used to replace them. See [reservation](RESERVE.md) for other data.
