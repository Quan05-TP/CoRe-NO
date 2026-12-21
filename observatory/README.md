# H10 · Reconstructing a hidden change from 75 exterior observations

**Results** · [Read the complete Chinese report](RESULTS_ZH.md) or the [primary score check](results/verified/SUMMARY.md).
Neither primary test passed. The reconstruction did not stably beat the strongest
same-layout control on any of the four panels. CFD benefited substantially
from changing sensor locations. The model fell back to its analytic prior on
that panel. The measured gains cannot be attributed to its learned update.

The [protocol](PROTOCOL.md) fixes the primary model, comparisons, held-out
panels and analysis before primary training and scoring. The two tasks are
to improve a reconstruction at fixed measurements and to place the same
number of sensors more effectively. A win on the second question does not
establish a win on the first.

- [Spatial dictionaries, target poles and identifiability](MODES.md) describe the first three modules.
- [Calibration](calibrate.py) uses 24 separate validation objects per source, with a constant-scale control and a Trace comparison. These are empirical transfer intervals.
- [Station design](DESIGN.md) uses source data alone. An explicit [synthetic experiment](conditional.py) tests both noisy recovery and exact aliasing.
- [Sampling and public data replay](DATA.md) explain the 976-window inventory. [Lake validation](LAKE.md) is a separate retrospective experiment.
- [Controlled learning](SYNTHETIC_FIT.md) evaluates the actual operator on known recoverable dynamics and spatial distribution shifts. A copy of the [layout](supplement/synthetic_fit/Acoustic.json) and [results](supplement/synthetic_fit/summary.csv) are available.
- The [early selection](EARLY.md), [mode coupling](COUPLING.md) and [spatial versus temporal allocation](ALLOCATION.md) experiments are supplementary. Their [prediction digests](pre_score.json) were saved before real-data scoring.

## Reproduction

Use Python, NumPy, torch, h5py, requests and a BLAS limited to one thread per process. For the lake appendix see its separate dependency list. Run the unit tests from the repository root.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s observatory -t . -p 'test_*.py'
python -Bu -m observatory.replay /separate/data
~~~

Use a separate evaluator to keep the labels out of the experiment directory.
The historical layout comparison depends on the earlier H3 Mixer and H8
DelayRoute weights as well as the H9 source and paired inputs. The earlier
runs document how to reproduce these files. The production tree needs
latent3/models, path8/hybrid, transit9/public, transit9/pairs.npz.
Let LEGACY be that directory and B an unused directory two levels below it.
On shared storage for two 4-card hosts, copy only source, selection.json
and queries from the replay directory into B. From the repository root run
the following with OFFSET=0 on one host and OFFSET=4 on the other.

~~~sh
bash observatory/run.sh "$B" "$OFFSET" "$LEGACY"
~~~

The actual staged launch began the old 216 budget fits with launch.sh while
the new model was being tested. Four concurrent inputs processes produced
the caches before chain.sh joined the live scale locks. The chain does the
same work from scratch when no scale replay is active. It verifies completed
model receipts on a restart. After both hosts finish, record the printed seal
on a separate machine. The scoring command recomputes all 655 file digests
against that supplied seal before loading labels. Use a new output directory
for every scoring pass.

~~~sh
cp -r /separate/data/labels "$B/"
python -Bu -m observatory.score "$B" "$OUTPUT" "$PIN"
~~~

The training-run SHA-256 hashes cover actual stored inputs and weights.
Budget-limited training can produce different step counts when repeated.
The seal covers the forecast archives including the auxiliary intervals.
The summary tables use physical units and preserve both selected actions
and full-model post-update diagnostics. Updated predictions and reversed
histories are not eligible as deployable competitors.
