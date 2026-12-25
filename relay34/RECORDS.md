# Frozen file inventory

All records are available. The definitions, including the pre-scoring
[header correction](../aperture32/HEADER.md), are unchanged. Verify
the case order, API address digest and byte digests before using an
input. Do not unpack a target at this stage. A comparison plan and
prediction commitment must follow in separate steps.

|Reservation|Panel|Cases|Groups within panel|
|---|---|---:|---:|
|[H32](../aperture32/RESERVE.md)|Wave-Layer|308|308|
|H32|Wave-Gauss|308|308|
|H32|PDEArena Smoke|200|8|
|H32|Stellar envelope|108|1|
|H32|Passive tracer|288|8|
|H32|Stratified buoyancy|288|8|
|[CBL](../reach33/RESERVE.md)|Atmospheric buoyancy|768|1|
|[SpaDenRIR](../reach33/ROOMS.md)|Simulated rooms|5,120|32|
|[MeshRIR](../reach33/ROOMS.md)|Recorded room|3,072|1|

[H32 hashes](full1500.json) cover 1,500 windows and 634 unique group
labels, including seven labels shared between TIDE configurations.
The 816 available starting-field hashes are distinct. The same
checks cover [CBL](../reach33/cbl768.json), [simulated](room5120.json)
and [recorded](mesh3072.json) rooms with their separate field formats.
There are 10,460 windows altogether. No count of groups here represents
a count of physical laws. Only the two Wave sets and a version of Smoke
are familiar development families. Proximity to the source simulators
is a separate concern even for a new provider.

Run inventory from [H32](../aperture32/inventory.py), [CBL](../reach33/inventory.py)
and [the acoustic arrays](rooms_index.py) to validate stored files.
The acoustic arrays were subjected to the fixed, shared instrument
filters before limiting each prediction to 75 transmitted values.
