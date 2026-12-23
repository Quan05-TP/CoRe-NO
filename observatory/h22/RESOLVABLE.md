# Resolve coinciding 3D pilot readings before any selection

A check of the original 416 slab simulations found 355 within-file
duplicate pilot records and 390 excess records overall. The 13,312
histories gave only 12,922 unique 16-reading prefixes. Initial seeds
were already disjoint. Several low-amplitude motions decayed into
profiles that the stored precision could not distinguish. Two shared
pilot patterns crossed partitions. This included a confirmation group.
The original inputs in the [earlier description](INTERVENTION.md)
must therefore be superseded. No original forecasts were made for
the public trial or the reserved confirmation set. Historical screens
on the earlier train and development files remain exploratory.

The following [deterministic rule](resolvable.py) applies to the
34 files with any repeated 16-entry pilot inside one file or between
files. It is fixed **before** replaying trajectories.

1. Leave the original directory untouched. Preserve every other file
   byte for byte. Keep the seed, initial condition, grid, material,
   sampling stride, common clock for all four cells, views and fold.
2. In file index order shift the entire set of eight quartets **back**
   by exactly one recording interval at a time. Use the latest window
   whose 32 pilot vectors are all distinct and do not match any
   originally recorded slab pilot or any earlier replacement. Never
   examine a prediction, contrast skill or reference magnitude to
   decide the window. If no window passes, fail and report.
3. Confirm all training, development, calibration, design, reserved and
   public partitions are disjoint by pilot. Record all old and new
   hashes, cutoffs and shifts. The selection data inventory and probe
   receipt must both bind the new files.

This conditions these simulated cases on distinguishability at
the precision of the pilot. It changes the simulation clock distribution,
especially for the 3D material with rapidly decaying velocity.
It does not change the public cohorts, task, method roster or budgets.
The confirmation set can test generalization within this restricted
simulator. It cannot measure the prevalence of truly identical traces.
The original counts are evidence of that limitation. No attempt to
modify the public data on this basis is admissible.

~~~sh
python -Bm observatory.h22.resolvable slab BLOCKS HOME/resolved
python -Bm observatory.h22.resolvable others BLOCKS HOME/resolved
~~~
