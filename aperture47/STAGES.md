# Additional tests with the paired A simulations

Freeze a second test in [De Paoli, Pirozzoli and Kondic](https://zenodo.org/records/17529345),
released under CC BY 4.0. See the [paper](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/flow-morphology-and-patterns-in-porous-media-convection-a-persistent-homology-analysis/D0A081191E068B5E6341D0ADD11D269A).
The A series varies the domain at a common Rayleigh number of 10,000.
These are additional runs in the same physical family as the C tests.
The first and second movies can be very different. Keep the two stages
separate and pair by simulation ID in inference. They do not count as
two independent systems. Do not assume the sampling interval matches C.

No H47 scores have been seen. We inspected the ZIP inventory, published
reader and the names, types and dimensions of selected HDF5 datasets in
A9 and A10. Both releases are on the same publicly available record.
Use all ten simulations, both stages, and the last seven snapshots of
each movie. Take the last five of those seven for the H47 schedule.
Keep seven for any further geometry checks. No change in the 75 readings.
Use all 3 consecutive five-frame windows of the last seven for H47 as
independent *queries* with possible overlap, without any sharing of
inputs, context or adaptation across queries. The last five define
the last query. If fewer than seven frames are available, pause this
test and report a protocol amendment before examining any predictions.

Use a torus in the two periodic horizontal axes. Center the 20 by 20
tiles at each pair of odd eighths of the dimensions rounded down.
Use block averaging with integer stride 1 and 2. The smallest grid on
either axis must support 40 distinct sites. Keep the axes as stored
after removing singleton dimensions. Use the original floating point
temperature data for averaging, then round to float32 for the experiment.
Each stage has 10 × 16 × 2 × 3 = 960 windows. Do not select angles or
patches using variability. Report all three delays, *including failures*.

Apply the frozen [Concord](RESERVE.md) to these data. Use the 21
practical references on each of the same two layouts. Retain all
ablations. Use the same eight seeds and both clocks. No new models
or tuning on this release. Pair the two stages by run across bootstrap
replicates, and report their equal-weight mean. Use the same pointwise
seed and interval rule as in the original panels. No claim of new
physical laws, independence of patches, or population generalization
from this small set of domain sizes.
