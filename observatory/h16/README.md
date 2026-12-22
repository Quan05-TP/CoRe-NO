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
