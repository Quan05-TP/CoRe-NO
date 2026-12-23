# Disjoint replication of individual measurement selection

The [collector](collect.py) samples from the same four archive
conditions as [H19](../h19/DATA.md) with the same observable,
strictly masked 10 × 10 square and central 4 × 4 increment.
No main-run trajectories are reused. The settings share generators
with the earlier experiments. A new start is insufficient evidence
for transfer to an unseen governing equation.

|Panel|Source|Cases|Primary independent unit|
|---|---|---:|---|
|Layer|[Wave-Layer](https://huggingface.co/datasets/camlab-ethz/Wave-Layer), global 10212 to 10271|60|start|
|Gauss|[Wave-Gauss](https://huggingface.co/datasets/camlab-ethz/Wave-Gauss), global 10212 to 10271|60|start|
|Forced|[Dedalus](https://huggingface.co/datasets/ajthor/rayleigh-benard-pi-dedalus), train shards 92 to 115|120|24 files with 5 drivers each|
|Volume|[3D RBC](https://huggingface.co/datasets/tmarkmann/dataset-rbc-fno), Ra 2500 train runs 0 to 23|192|24 runs with 8 tiles each|

The [loader](https://github.com/camlab-ethz/poseidon/blob/main/scOT/problems/wave/acoustic.py)
and [base split](https://github.com/camlab-ethz/poseidon/blob/main/scOT/problems/base.py)
specify the original full-information setting. The wave cases above
come from the validation range. We hold them out as an independent
replication for the sparse task. Forced and Volume use unused parts
of the original training splits in the same way. No public leaderboard
claim follows from this protocol.

The audit compares 120 new wave initial hashes to 736 historical ones,
120 new forcing tuples to 640 historical ones, and 24 new temperature
starts to 40 historical ones. It checks all input and target file
hashes. The [export](panel.py) shuffles exterior values, removes all
IDs and retains only the union of the two standard arrays. All 432
pilots are unique and nonconstant. The 124 candidate columns are
exposed to a sequential policy through [a one-scalar interface](stream.py).
Every reader consumes a subset of 75 values, including the same 16
pilot readings. The extras require archived sensors at 24 positions
and seven possible observation times. The complete histories and
internal answers stay with the curator.

* Cohort `c514b45eb566593293939de8330b0a1883c8ed98e30e77cde609be2aed82486c`
* Manifest `e779e745369c7787e48c7cda46d1f9488996cb76911effa89623bce275d104c9`
* Exterior table `775f150e3aab26fc3b2fa2425368887c7efa7d01bd7ce7d14bbae499d6e11691`

~~~sh
python -Bm observatory.h20.collect CURATOR waves 4
python -Bm observatory.h20.collect CURATOR thermal H16 4
python -Bm observatory.h20.collect CURATOR volume 4
python -Bm observatory.h20.collect CURATOR audit H19 H16 H18
python -Bm observatory.h20.panel CURATOR BLIND
~~~
