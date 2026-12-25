# Exterior measurement design and transfer

* [Development results](development/PILOT.md) and
  [source design](design.py) ask which measurements have predictive
  value outside the simulation family.
* [Reservation](RESERVE.md) and [header notes](HEADER.md) specify a
  separate panel of public trajectories. These documents concern
  collection. Neither selects a model nor reports test performance.
* The training code sees synthetic data alone. The released H29 panel
  is development data. Reserved histories and targets are outside the
  development program.

## Rebuild development

Run from research423 with Python, NumPy, SciPy, PyTorch with CUDA,
CuPy, h5py, requests, threadpoolctl, scikit-learn and numcodecs.
Use a new scratch directory separate from the already scored
CoReNO-H29 directory. The latter contains the released local copies
described in [H29](../inverse29/RESERVE.md).

```sh
python -m aperture32.study ./study32 /path/to/CoReNO-H29
```

The command creates simulations, verifies historical inputs, loads
the saved scalar addresses, runs the Gaussian sweep, trains 42 models
and fits the acquisition policies. Both the released addresses and
the common sampled rows are checked. Wall-clock checkpoints depend on
the device and system load. The [study entry point](study.py) also
offers a join step for existing training logs. To regenerate the
addresses themselves, use design.program with the four stored
sensitivity matrices from the [H31 challenge](../resolve31/challenge_pairs.py)
and tracks.program on the Study split. The variance-only layout in the
Gaussian sweep needs 228 padded addresses across reflections. It was
never passed to the 224-slot individual neural reader.

## Curation

[Pressure](pressure.py), [density](archive.py) and [TIDE](tide.py)
are curator processes. For TIDE the optional ranges argument enables
4 MiB fragments. Verify the entire file length and LFS SHA-256 before
decoding and remove only the newly fetched fragments of a verified
object. Restart at an already committed group without replacing any
answers. Raw fields, histories and answers are excluded from Git.
