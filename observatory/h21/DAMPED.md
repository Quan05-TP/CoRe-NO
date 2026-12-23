# Transfer to damped waves

Use all 1,200 test episodes in [the ZEBRA wave release](https://huggingface.co/datasets/sogeeking/wave)
at revision `758c061b711fdc49f585ebb8d31082c20719a96b`. The
[ICML paper](https://proceedings.mlr.press/v267/serrano25a.html)
addresses a different forecast problem. Its [Appendix B.7](https://arxiv.org/html/2410.03437v3#A2.SS7)
describes the damped wave equation. Interpret neither the published
benchmark scores nor the physics parameter conventions as ours.

In our test file there are 120 distinct pairs of stored c and k, with
ten different seeds each. All initial field hashes are distinct.
Cluster by the actual pair in the file, including all ten trajectories
on each draw. No example has access to any neighboring episode.
The two channels are 64 × 64 arrays saved at 30 indices. Field zero
begins as a nonconstant nonnegative field and the second channel
begins identically at zero across the entire test set. As a separate
check on the first validation example, correlation of consecutive time
differences of the first field with the midpoint average of the second
was 0.99828. Use only field zero. Frame 27 is the cutoff, and frame 29
minus frame 28 is the held increment. [Disjoint area averaging](../../ident/panels.py)
places both mask boundaries on native pixel edges. The [reader](damped.py)
removes the full 10 by 10 interior at every measured time and emits only
the shuffled 124 candidate values for the [75-scalar task](../h20/DATA.md).

The paper and archive disagree on the parameter ranges and boundary.
The stored c ranges from 108.08 to 491.92 and k from 0.505 to 48.48,
and the file reports Dirichlet. The paper lists the ranges in the
opposite order and describes Neumann walls. We use neither boundary
condition as a test input and make no claim about speed in physical units.
In particular this is a scalar wave transfer result. It is not experimental
validation on microphone signals.

* Input HDF5 SHA-256 `44b0746de56fcff3860677a580c17d242e6748d47d63256128cb34af760405c8`
* Curator ledger `3935f532cb0824d10fe5ba537e95d5c06dbc6f7c9664d1d2d4523622d4a08164`
* Blind manifest `f32def5981cbd731d88b56ac26a88d23d10f32379d76184bf734ebf07f4e8551`
* Exterior table `787a17875a0a9b2a95b197efc53afdb42bd6f89e51f3146dffc28f5b67a15046`

~~~sh
python -Bm observatory.h21.cache CURATOR/raw damped
python -Bm observatory.h21.damped CURATOR BLIND
~~~
