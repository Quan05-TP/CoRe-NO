# Instrument and information boundary for the RIGNO pair

See [pre-download reserve](https://github.com/Quan05-TP/CoRe-NO/blob/1ee546cb4b37abe9ff83cc3dfa0ef32b31179e6a/infer60/RESERVE298.md). File headers and coordinates have been read. No solution values have been inspected. Initial coordinates, boundary and general sine class can be used. Known coefficient variants must be labeled separately.

| Name | Disk | Elbow |
|---|---:|---:|
| Native coordinates | radius 1 disk centered at (.5,.5) | [0,1]² minus the upper-right quadrant |
| Native nodes | 16,431 | 14,047 |
| Reconstructed triangles | 32,441 | 27,590 |
| Center | (.5,.5) | (1−1/√2,1−1/√2) |
| Nearest observed distance | .500371 | .146467 |
| Farthest target distance | .028652 | .015722 |
| Boundary nodes in 388, then 33 | 45, 2 | 51, 9 |
| Distinct scalar readings per request | 3,991 | 3,991 |

Both files have 1,500 scalar trajectories at 21 frames each. The native coordinates match the [reference loader](https://github.com/camlab-ethz/rigno/blob/main/rigno/dataset.py). For Heat-L-Sines the text in [Appendix D](https://openreview.net/pdf?id=ahJfROJOYt) shifts the first axis by .5. The same appendix's 100 steps at .00005 would span .005, while the loader's interval ends at .002. Treat both as literature-based controls. Our unknown parameter is a propagation scale per recorded frame, independent of conventions about physical units. Include native and half-shifted sine products in the common dictionary on each mesh. Report the difference between inferring parameters within a family informed by source code, and recovering an arbitrary operator.

The observation design includes boundary samples with prescribed values. We report their count rather than replacing them with more informative locations. No nominal data budget discount for an exactly zero measurement. The distances are task specific and are not comparable to gap 14 on a Cartesian mesh. No physical sensor is moved to a regular grid. The geometry-only code assembles linear triangular finite elements from native positions. Matching element counts does not verify the exact published connectivity, mass matrix or integrator.

The hashes below refer to little-endian int64 indices in history, late, target order.

* Disk `fc907f8bfbf953084d900750ab303ac0d10523011300518c5b178fb1c608f076`
* Elbow `be2b6d5c9f50cf787c6b247a9f62b591d57d91b8a45f75997112af850b3cc4a4`
