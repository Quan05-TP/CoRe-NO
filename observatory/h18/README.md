# H18 · Which dynamics can a trace determine?

The [protocol](PROTOCOL.md) describes the evaluation and criteria.
See [archives](DATA.md), [development](DEVELOPMENT.md), [mathematical
criteria](THEORY.md), [motions](MOTION.md), [analytic
witnesses](WITNESS.md), [numerical stress tests](NUMERICS.md) and
[external baseline adaptations](REFERENCES.md).

## Reproduction order

Use the repository root and a Python environment with NumPy, SciPy,
h5py, PyArrow, requests, PyTorch with CUDA graphs, and CuPy matching
the installed CUDA runtime. Reference the read-only H16 and H17
training stores under sibling directories named obs16_1223/run and
obs17_1223/run. The latter contains the development archive created by
[H17 archive](../h17/archive.py). The following validations use synthetic
fields and temporary directories. Rehearsal scores are artificial.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s observatory/h18 -t . -p 'tests_*.py'
python -m observatory.h18.rehearsal 80
```

Run these data-curation steps in a **different** directory from the GPU
root. Use variables D14 to D17 for existing curator directories as
specified in earlier protocols. C holds H18 curation and the protected
responses. Redownloaded records are compared to pinned identities.

```bash
python -m observatory.h18.pressure "$C" 5
python -m observatory.h18.forced "$C" "$D16" 3
python -m observatory.h18.volume "$C" 4
python -m observatory.h18.smoke "$C" 4
python -m observatory.h18.cohort "$C" "$D14" "$D15" "$D16" "$D17"
for a in materials forced volume smoke; do
  python -m observatory.h18.interior "$C" "$a" 4
done
```

Only copy the four files from C/blind to run/blind on the shared GPU
store, and the H17 development archive to run/development. Use one
worker per GPU with a unique slot in 0–7. On a machine with eight
devices the complete run after staging is

```bash
for slot in {0..7}; do
  CUDA_VISIBLE_DEVICES=$slot bash observatory/h18/run.sh run ../obs17_1223/run "$slot" all &
done
wait
python -m observatory.h18.seal lock run ../obs17_1223/run
```

On two four-GPU machines use slots 0–3 on one and slots 4–7 on the
other, with local device ID slot modulo four. Both hosts share the
storage. Per-slot progress can be resumed under the same definitions.
Only slot zero creates a shared inventory and nominates a model.
Publish the nomination digest as soon as it exists, before scoring.
After all workers report completion, lock and publish the prediction
digest. Bring the files listed in seal.json back to an isolated replay
directory R, along with seal.json. On the curator side use a fresh
report directory per replay.

```bash
python -m observatory.h18.score "$C" "$R" "$PIN" report
python -m observatory.h18.verify "$R" "$PIN" report observatory/h18/results
python -m observatory.h18.verify observatory/h18/results
```

The public check independently recomputes nomination and the tournament
from released development records and paired risk tensors. It does not
rerun the GPU training or reconstruct every per-pixel prediction.
Wall-time caps, GPU model, library versions, GPU clock state and host
overhead can change the number of updates on reproduction.
