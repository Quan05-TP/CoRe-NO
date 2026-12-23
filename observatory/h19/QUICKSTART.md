# Reproduction from a new allocation

The launch used two four-GPU nodes sharing the same disk. To reuse
the exact layout, use [run.sh](run.sh) once per GPU with global slots
0 to 7 and one visible CUDA GPU. The file barriers synchronize slots
across machines. [eight.sh](eight.sh) wraps these steps for an existing
allocation with eight visible GPUs on a **single host**. It does not
allocate hardware. Both require Linux, Bash, flock, Python, NumPy,
SciPy, CUDA PyTorch with fused AdamW, and CuPy matched to CUDA.
Collection also uses requests and h5py.
The optional offline conic tests use Clarabel.

1. The curator prepares [the public archives](DATA.md). Build the
   historical development arrays with
   `python -Bm observatory.h19.archive H15 H16 CURATOR`.
   Verify the identity, blind and validation hashes in DATA.md.
   The historical curator folders supply the prior identity records
   and historical development examples. This is a dependency for
   reproducing the archived experiment.
2. Give the trainer a new work directory RUN with only the curator's
   `blind/` and `development/`. Keep targets and the curator directory
   outside the training account. Run the following from the Git root.

~~~sh
bash observatory/h19/eight.sh RUN fresh
~~~

This simulates the six original sources, checks every packed row
against raw readings and partition indices, launches six more
simulations, runs the registered tournament and writes the seal.
No previous weights are needed. To use the already generated H15 raw
simulations with historical packed arrays as in the actual experiment,
substitute the following commands. The H16 inventory here supplies
the independent copy of older common features and targets for verification.

~~~sh
python -Bm observatory.h19.repack RUN H15_RAW H16_RUN
bash observatory/h19/eight.sh RUN prepared
~~~

On two nodes, after preparing the repacked original sources, replace
the second command with eight individual slot jobs. Each job runs
`bash observatory/h19/run.sh RUN RUN SLOT` once. Check all eight
completion messages before running
`python -Bm observatory.h19.seal lock RUN RUN`.
The fresh path omits provenance hashes of the unused older views.
A different training inventory hash is expected. Numerical library
versions and hardware throughput affect timing and fitted checkpoints.

Publish the nomination and the SHA-256 of RUN/seal.json before scoring.
Only the curator runs the next steps with the published PIN. REPORT
and RELEASE must be new paths. Preserve RUN for verification.

~~~sh
python -Bm observatory.h19.seal verify RUN PIN
python -Bm observatory.h19.score CURATOR RUN PIN REPORT
python -Bm observatory.h19.verify RUN PIN REPORT RELEASE
python -Bm observatory.h19.verify RELEASE
~~~

[Protocol](PROTOCOL.md) · [Numerics](NUMERICS.md) · [Selection](nominate.py)
