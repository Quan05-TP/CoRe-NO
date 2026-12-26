# Exterior transfer after H36

H36 has been scored. H38 has been locked and is still running.
The following additional cases are reserved before opening their
signals. They are **separate episodes under familiar simulators**.
They are not independent PDE families or an untouched official provider
benchmark. Training or adapting with answers from this continuation
is prohibited in the planned test. The investigator controls both
sides. A later plan must identify the estimator and decision rules
before releasing these observations.

* Use all remaining [SpaDenRIR](https://zenodo.org/records/21618947)
  files 064 through 099 under CC BY 4.0. Same plane, five sources,
  instrument, crop, two strides and offsets as
  [H36](../reach33/ROOMS.md). Require 36 distinct room IDs not in
  H36 or H38, 160 records each. No measured signal is used for aligning
  wavefronts. Keep 5,760 windows. Resample whole rooms.
* Use all 24 remaining training initializations numbered 43 through
  66 of the [SAIL archive](https://github.com/SAIL-project/RayleighBenard-Dataset/tree/5119f3e64a8a034daf1ab0fdc1a89b1317d42427/data/checkpoints).
  The authors call this train. We reserve these starts for evaluation
  only. H38 used 67 through 78 and numerical tests used 42.
  For each of Ra = 10⁴, 10⁵, 10⁶ take the exact same 112 by 240
  Galerkin solver, .0025 step, centered finite volume views, clocks
  and reporting rules as the [coupled heat test](../pulse38/TEMPERATURE.md).
  These are our own numerical continuations. Keep 135 windows per
  initial condition and level, 9,720 in total. Check for exact repeated
  starts and draw all three levels using shared suffix indices.
  Do not count them as three independent PDEs or assume convergence
  of one simulation guarantees convergence of the others.

The fixed-array comparison uses exactly the 75 scalar exterior
observations in H36, the same estimated change over the last two
frames and a central 4 by 4 fully inside the hidden 10 by 10.
Any acquisition study drawing on a wider exterior pool must stay
separate and state costs per measurement and per distinct site.
Report all prescribed views and low-energy records. No prediction
may use case metadata, other test windows, timestamps or answer
values. Archive, address and time identifiers are for the curator.
Hash the readings and answers separately, and freeze all predictions
before scoring. Do not send the answer directory to workers.
Record problems with the source inventory before continuing.
