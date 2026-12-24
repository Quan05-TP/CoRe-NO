# Symmetries and directional supervision

[Reader](orbit.py), [448 intermediate and final measurements](results/orbit/curves.csv),
[64 run receipts](results/orbit/identity.csv), [means by layout](results/orbit/means.csv).
Two seeds, two layouts, 16 network variants, 32,768 steps of 128 quartets per family.
All checksums of final states were verified on the cluster. Median GPU
utilization at the recorded snapshots was 84%. Several CPU-side operations
intervene before those snapshots. Scores below are **development only**.
They use the definitions in [Evolution](EVOLUTION.md) and the layout
pair selected for further development, Twelve and Thermal1Now. They
are not comparable to the mean over eight arrays of [Transit](TRANSIT.md).

| Training rule | Layer | Gauss | Plate | Pulse | PulseSign | NewSign |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orbit |37.54|39.41|24.41|16.37|12.50|8.30|
| NoOrbit |33.13|33.83|20.12|13.06|9.65|6.91|
| Even |37.75|39.67|23.02|15.05|9.33|8.14|
| NoPhase |37.35|39.37|24.52|16.40|12.67|8.94|
| NoBand |37.49|38.96|24.57|16.21|11.74|8.69|
| Cartesian |37.68|39.93|24.55|16.39|11.48|8.67|
| Dense |36.93|39.87|25.28|16.58|1.98|−4.37|
| NoDiff |37.29|39.09|25.16|16.52|3.65|−4.02|
| Global |37.04|38.52|23.25|15.53|14.14|11.26|

* **Orientation matters.** Re-indexing the same 75 measured values,
  predicting under horizontal and vertical reflection, transporting
  predictions back to the physical frame, then averaging improves
  ordinary skill by 4.41, 5.59, 4.29 and 3.31 points over repeating
  the original orientation. All four paired runs favor it on every
  ordinary panel. The mask carries missing positions. Removing the
  sign change for vertical reflection costs about 1.4 and 1.3 points
  on plate and pulse. A scalar level convention remains part of this
  inductive bias. There is no unconditional symmetry claim.
* **Supervising weak changes can be decisive even when overall errors
  scarcely move.** In the direct coordinate output Cartesian relative
  to Dense, the changes on Plate and Pulse are −0.73 and −0.18 point
  but +9.49 on PulseSign and +13.04 on NewSign. All four paired runs
  improve on both signed metrics. On Thermal1Now this moves NewSign
  from −12.62 to +9.72. Increasing the contrast weight further within
  the packet model (Global) improves NewSign by 2.96 over Orbit while
  sacrificing ordinary accuracy in all four means.
* **The phase interpretation is still unproven.** Compared with NoPhase
  the mean changes on Layer and Gauss are +0.19 and +0.04, favoring
  Orbit in three and two of the four paired runs. Direct Cartesian is
  stronger in both means. A flexible decoder can encode most of the
  phase in the input to its rotation. The computation of suppressed
  branches in these development controls remains in the graph.
  Time-limited evaluation needs a direct reader that skips those branches.

We will separate data acquisition, the orientation prior, supervision
of differences, and the propagation mechanism. The two seeds share
test cases and are too few to support claims of stability.
