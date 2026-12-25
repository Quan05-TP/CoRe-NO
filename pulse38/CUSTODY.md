# Exterior-only archive checks

[Prospective design](RESERVE.md) · [Custody index](records.json) ·
[Auditor](inventory.py) · [Wave](acoustic.py) · [Convection](velocimetry.py)

All 11,393 window identifiers were accounted for. The 32 simulated
room IDs, 1032 through 1063, are disjoint from the H36 room IDs.
All 12 measured room planes match the expected contiguous extents.
There are three measured flow records, each observed at 19 cutoffs.
No missing velocity vectors occurred in any requested bin at any
width. This check does not compare model accuracy. The model choice
and scoring rules must be fixed before issuing any readings.

The [index](records.json) has SHA-256
`8c769a5369c555fe1b8c576d54b7e6dfdb472a035c9a3e949d2b33fbd3aedde0`.
It gives byte checksums, extraction metadata and axes, never field
values. The final check compares both compressed records to their
digests without decoding signals. Reacquisition can change the
order and count of the logged provider requests, especially on
resumption. Compare the requested intervals, uncompressed slab
checksums and arrays when checking a fresh run. No unrequested
file range is certified by this record.

Use the Python environment for the preceding studies with SciPy
and h5py. From the package parent on the curator machine, call
`acoustic.simulated(work)`, `acoustic.measured(work/"held")` and
`velocimetry.reserve(work/"held")` with a fresh pathlib directory.
Then execute `python -m pulse38.inventory WORK/held H33/rooms NEW.json`.
Omit all three arguments to check just the synthetic coordinates,
empty-cell handling, filter delay and absence of future leakage.
Do not place either of the field directories in a prediction bundle.
