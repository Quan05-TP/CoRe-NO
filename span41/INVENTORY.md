# Inventory for reserved transfers

[Pre-acquisition plan](RESERVE.md) · [Acquisition](prepare.py)
· [Verification](inventory.py) · [Manifest](records.json)

The 108 reserved blocks give 15,480 unique window IDs. The 36 room
identifiers complete the index range 1000–1099 when joined to the two
previous trials. There are no duplicate observed file hashes or repeated
initial checkpoint file hashes with those trials. These checks compare
bytes. They do not establish statistical independence or disjoint
physical orbits. In particular, close states related by translations
are plausible in a periodic channel. Comparisons must keep all views
of each realization in a single block, pairing suffixes across Ra.

|Panel|Blocks|Windows per block|Total|
|---|---:|---:|---:|
|Room|36|160|5760|
|Benard10000|24|135|3240|
|Benard100000|24|135|3240|
|Benard1000000|24|135|3240|

The archive table is SHA-256
`7a640d33c88cc463fdedf810f6b913183ecd4a5b86391c931c45663e13eca565`.
The audit checks membership, byte digests, source identifiers, all clocks
and unique names. It opens neither array. Development uses the separate
start 42, other released historical episodes and new independent
random draws. No data file will be published in this repository. The
[SAIL checkpoint tree](https://github.com/SAIL-project/RayleighBenard-Dataset/tree/5119f3e64a8a034daf1ab0fdc1a89b1317d42427/data/checkpoints)
and [SpaDenRIR](https://zenodo.org/records/21618947) are the sources.
The latter is by Mads Lang Matthesen et al., licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The response definition, measurement filtering and numerical
continuations are specific to this study.

To recheck, pass the GitHub recursive tree at the revision above,
the local `held` path and H36's room folder to `inventory.audit`. Use
`inventory.checks` to reconstruct the ordered case table before drawing
any query data. Only the curator may release the 75-column matrix after
fixing the next prediction protocol.
