# H27 · Short history under changed observation conditions

[Study design](RESERVE.md) · [Provenance](sources/records.json) ·
[Exterior lock](sources/locked.json) · [Trace controls](sources/local.json)

The [H26 program](../response26/packet.py) stays byte-for-byte fixed.
The [extension](packet.py) contains the controller and reporting code.
Order each array by a single pseudorandom permutation. On each of
eight devices evaluate 120 of the 960 network forecasts. Reuse the
original 480 fits, with source-only recalibration. No challenge data
are used in that recalibration. Reproduce every Gaussian probability
using the independent contraction. Additional competitors use the
same observed scalars. The three fitted classical methods have separate
training and inference costs. The two physics-inspired Trace controls
run on CPU and the zero forecast is exact.

|Panel|Independent unit or fixed set|Windows|Sampling support|
|---|---|---:|---|
|Periodic|528 test starts|528|0.1 step|
|Hamburg|two fixed runs|12|approximately 2.5 or .25 solver time units|
|Spectral|one fixed run|19|approximately .2027 solver time units|
|Infrared|one fixed recording|1,339|0.354–1.091 s between selected frames|
|Maze|200 previously unused trajectories|200|4/201 step|

The 728 pressure and scalar-wave first-frame hashes are distinct
within this set. Maze is a familiar source. No across-paper identity
claim follows from these hashes. The thermal archives come from
different producers. Width and height are each mapped to 20 bins.
Thus a square in observation coordinates is not necessarily a
physical square. No use of physical time or aspect ratio by a network.
For Infrared, ordering the 20,593 sparse samples according to the mask
in C order remains a convention. A thermal imaging success would
measure spatial extrapolation of surface temperature in this convention.
It would not resolve 3-D convection or identify a new causal law.

Run the following in the repository root using a private working folder.

~~~sh
python -Bm horizon27.transfer ROOT
python -Bm horizon27.thermal ROOT
python -Bm horizon27.waves ROOT
python -Bm horizon27.tests
python -Bm horizon27.simulation EMPTY_SYNTHETIC_OUTPUT 10000
python -Bm horizon27.packet Outside.zip
~~~

The offline curator uses `horizon27.custody inputs` with the source
folder, a new manifest directory and the path to an exterior-only ZIP.
Its two members are a float32 matrix of shape (2098,75) and its receipt.
The training host must have the checked H26 folder and the H27
extension on its module path. See [deployment](deploy.py), [receipt
audit](audit.py), [scoring](score.py) and [independent verification](proof.py).
Publish the audited prediction commitment before running
`horizon27.custody targets`. File checksums bind a particular execution,
including clock readings. Metadata, source, shape and array checks
have to agree independently of bytewise ZIP portability.

The 10,000-draw rehearsal used fabricated predictions and responses.
It verified all 2,016 single-reader and 234 group comparisons including
24 simultaneous decision rows. No actual field outcome is implied.
