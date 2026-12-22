# Independent replication on new propagation problems

This directory is separate from [H15](../h15/README.md). H15's held-out
labels and predictions do not feed training or model selection here.

## Data boundaries

* [Inclusion](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions)
  files 16 through 19 and [discontinuous material](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous)
  files 0 through 3 from The Well, Polymathic AI, CC BY 4.0. Use these
  training-partition files exclusively as a custom 800-trajectory holdout.
  Use pressure through frame 50 and predict frame 52 minus 51. Check file
  identities against the recorded H14 exclusion list, H14 test and H15.
  Compare the byte digest of initial pressure against the available H14
  startup ledger and H15. No startup field enters inference.
* [Dedalus variable heating](https://huggingface.co/datasets/ajthor/rayleigh-benard-pi-dedalus)
  by ajthor. The [generator](https://huggingface.co/datasets/ajthor/rayleigh-benard-pi-dedalus/blob/5ad3044ec6c272410b3ed868a2699dcc91bf17e0/rayleigh_benard_dataset.py)
  sets a Gaussian bottom-boundary perturbation. Its location, width and
  amplitude vary. The 200 official test cases share a conductive start,
  one Rayleigh and one Prandtl number. They support inference over changed
  forcing at this setting only. Forty training cases form an external
  development diagnostic. No public trajectory optimizes network parameters.
  Use buoyancy through archive index 26 and predict 28 minus 27. The
  saved times vary across trajectories. Only archive indices are supplied
  to readers. Store clock metadata for a separate diagnostic. No
  interpolation using intermediate or future observations.
* Resample onto a 20 by 20 grid. For Dedalus, use the actual periodic and
  Chebyshev coordinates and cell quadrature with separate native supports
  on opposite sides of the blind boundaries. Use the same hidden 10 by
  10 square and signed 4 by 4 central response as H15.
* Two 75-measurement actions share the first 16 scalar observations.
  FourHybrid uses lags 24, 16, 8, 1 and 0. Thermal1Now uses 4 through 0,
  including neighboring depths. The pressure and buoyancy archives both
  support every requested time. Each reconstruction uses just one action.
  Each input matrix, action and target gets an integrity record.

## Curator

Run from the repository root with NumPy, h5py, PyArrow, requests and
PyTorch. Run the first and second download streams concurrently if desired.
Only the anonymous staging directory goes to the inference node. Keep
the original fields and identifiers offline.

~~~bash
python -Bu -m observatory.h16.dedalus ROOT meta
python -Bu -m observatory.h16.dedalus ROOT train 8 5
python -Bu -m observatory.h16.dedalus ROOT test 40 6
python -Bu -m observatory.h16.sound ROOT 7 800
python -Bu -m observatory.h16.cases ROOT
python -Bu -m observatory.h16.cases ROOT H14_CURATOR H15_CURATOR
~~~


## Execution and replay

Use the [locked comparison](PROTOCOL.md) and [rationale](concept.md).
Use Python with NumPy, SciPy, PyTorch, CuPy for the CUDA toolkit, and Bash
with flock. The source archive from H15 is read-only. Transfer the blind
directory and the two development inputs. Leave the reference directory,
index and case records with the curator. The numerical source and historical
development directories are available on shared storage.

~~~bash
export PYTHONPATH=.:..
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -Bu -m unittest observatory.h16.tests observatory.h16.tests_inference
python -Bu -m observatory.h16.rehearsal 10000
python -Bu -m observatory.h16.archive RUN H15_RUN
# On each of two four-card nodes set OFFSET to 0 or 4
for i in 0 1 2 3
do
    CUDA_VISIBLE_DEVICES=$i bash observatory/h16/run.sh RUN H15_RUN "$((OFFSET+i))" &
done
wait
# Once, after all eight success messages
python -Bu -m observatory.h16.seal RUN
~~~

Before scoring, record the SHA-256 commitment independently. Copy only the
sealed inventory and seal.json from RUN to REPLAY. The digests include
the training receipts and program sources. The sealing pass also reads and
hashes the actual snapshots. The replay pass verifies saved predictions
and metadata and does not require model weights.

~~~bash
python -Bu -m observatory.h16.seal REPLAY "$SHA256"
python -Bu -m observatory.h16.score ROOT REPLAY "$SHA256" REPORT
python -Bu -m observatory.h16.verify REPLAY "$SHA256" REPORT RESULTS
python -Bu -m observatory.h16.verify RESULTS
~~~

The public replay recomputes the nomination, rankings, paired intervals,
source comparisons and verdict from the archived numeric risks. Recomputing
the original predictions requires the private run artifacts. The per-GPU
wall-clock budget may produce different update counts when retraining.


## Exterior station audit

Run the first command after sealing on the compute host. Transfer only
the three ATLAS files to the offline scoring host. The second command
uses the sealed predictions to check eligibility before reading outcomes.

~~~bash
python -Bu -m observatory.h16.station RUN ATLAS
python -Bu -m observatory.h16.station ROOT REPLAY "$SHA256" ATLAS STATION.json
~~~

This diagnostic compares rankings of sixteen source-derived linear
maps on withheld stations and the deep target. All input histories at
the queried station are set to zero weight in the corresponding exterior
prediction. The diagnostic selects a chart with all station residuals.
It is a descriptive test of transfer, with neither a new blind submission
nor a claim that a deployed gate has never seen the exterior readings.
