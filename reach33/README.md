# Condition on the unexpected part of a measured wavefront

[Development and limitations](development/RESULTS.md) ·
[Distance diagnostics](development/DISTANCE.md) ·
[Dry convective boundary layer](RESERVE.md) · [Room acoustics](ROOMS.md)

Recreate the development experiments with an existing local H29 release
and the simulation and history archives from [H32](../aperture32/README.md).
Use a fresh working directory, local Python, PyTorch with CUDA and CuPy,
NumPy, SciPy, h5py, requests, scikit-learn and threadpoolctl. Run commands
from research423. The first command checks CPU gradients and the 67-value
split. The second performs the experiments, including the H29 flow
reconstruction and historical Trace checks. It has no code path reading
a target from a new release.

```sh
python -m reach33.checks
python -m reach33.replicate ./work33 ./work32 /path/to/CoReNO-H29 ./tables33
```

The separate curator can use cbl.run with work33/held, rooms.mesh and
rooms.rooms with work33/rooms and work33/roomcache. The latter make
the two room reservations. The causal FIR assumes an initially
quiescent simulated source if its support starts before time zero.
The measured archive does not require padding. A test with synthetic
future contamination is provided in [relay34](../relay34/tests_data.py).
The 333-value archive is a set of potential exterior observables. Only
the 75 values of the selected layout can be sent to a reader. Neither
the room information nor any indicator of data source is a model input.
