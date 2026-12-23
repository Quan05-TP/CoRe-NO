# Can internal propagation be identified from an exterior history?

[Question and limitations](DESIGN.md) • [Operator](TRANSFER.md) •
[Data](DATA.md) • [Predeclared experiment](PROTOCOL.md) •
[Pre-test diagnostics](DIAGNOSIS.md)

## Reconstruct the archives

The experiment uses a curator and a fit node. Run from the checkout root.
Use NumPy, SciPy, PyTorch, h5py, requests and PyArrow on the curator.
Use CUDA-enabled PyTorch and CuPy on the fit nodes. See the H15 and H16
instructions to generate their historical and numerical source directories.
The development pool and public queries remain separate. The latter
must not influence fitting or the automated choice among three proposals.

Follow [DATA](DATA.md) for the blind inputs. Re-create the diagnostics
and assemble previously scored development cases on the curator with

~~~bash
python -Bu -m observatory.h17.depth_archive ROOT pressure 4
python -Bu -m observatory.h17.depth_archive ROOT thermal 6
python -Bu -m observatory.h17.archive H15_CURATOR H16_CURATOR/development ROOT/development
~~~

The H17 archive uses just the 40 external training cases of the H16
buoyancy development sample. Copy only the files
from ROOT/blind and ROOT/development into corresponding subfolders of
RUN. No hidden fields, condition labels, individual times or archive
members belong on the fit nodes. Neither this paper nor its scope is an
official leaderboard entry.

## Training

Set up the same H16 numerical sources at H16_RUN on both nodes using
read-only access. RUN must be on shared storage. The following commands
take a numeric slot in the range 0 to 7. Each slot owns one device.
Use OFFSET=0 for the first four GPUs, OFFSET=4 for the second four.

~~~bash
export PYTHONPATH=.:..
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -Bu -m unittest discover -s observatory/h17 -t . -p 'tests_*.py'
python -Bu -m observatory.h17.rehearsal 10000
for i in 0 1 2 3
do
    CUDA_VISIBLE_DEVICES=$i bash observatory/h17/run.sh RUN H16_RUN "$((OFFSET+i))" &
done
wait
~~~

The rehearsal uses fabricated signals with a planted winner. It checks
both directions of the replay. It does not measure generalization.
Record the SHA-256 of RUN/nomination.json separately once all development
receipts are present. When all eight slots print completion, seal on one
node only, hash-checking weights and numerical sources.

~~~bash
python -Bu -m observatory.h17.seal lock RUN H16_RUN
~~~

Commit the digest before scoring and retain an independent copy of
seal.json and every listed member as REPLAY. Recreating weights from a
clock limit can change the number of steps. Replay and retraining test
different things. For a new run, use its own commitment files.

~~~bash
python -Bu -m observatory.h17.seal verify REPLAY "$SHA256"
python -Bu -m observatory.h17.score ROOT REPLAY "$SHA256" REPORT
python -Bu -m observatory.h17.verify REPLAY "$SHA256" REPORT RESULTS
python -Bu -m observatory.h17.verify RESULTS
~~~

## Reading the reports

- Raw risk uses every query. The fixed-layout and legacy-policy comparison
  includes the nominated architecture itself as a challenger. Every other
  reader can compete at both fixed layouts and at the same pilot decisions.
- The public verifier reconstructs rankings, sensitivity intervals and
  development nomination from anonymized sample risks and receipts.
  It checks if a common action can explain the results of all readers at
  every query. Exact field recomputation requires the curator archives.
- In lag.csv a larger previous value means the same predicted field
  resembles the preceding true increment more than the synchronous one.
  The aligned comparison uses only the two middle times of the final four.
  Depth runs from 1 at the first unobserved ring through 5 at the middle
  cells. The additional center record pools depths 4 and 5.
- In propagation.json the interventions force the same Flow branch on
  every latent channel and orientation. Average branch mass cannot
  generally reproduce the model, which integrates channel-wise before
  summing. The oracle picks one forced branch after observing the target.
- Each of the five risk files includes method, seed and trajectory axes.
  In ablation.csv expansion compares ten to the original eight sources.
  Extension compares eight sources with the two wide priors replaced to
  the original eight. Omission compares all sources to the opposite family
  only. When the layout is not fixed, each regime has its own pilot.
