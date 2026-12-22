# Learning when and what to measure for hidden dynamics

[Results and limitations in Chinese](RESULTS_ZH.md) · [Formal comparisons](results/contrasts.csv) · [Exploratory acquisition replay](value_results/summary.csv)

[Locked protocol](PROTOCOL.md) · [Acquisition](policy.py) · [Response model](model.py) · [Calibration](calibration.py) · [Previous evidence](../h12/RESULTS_ZH.md)

## Problem

Given an exterior archive from nine historical frames, estimate the signed
change from future frame 1 to future frame 2 on the 4×4 center of a 10×10
blind square in a 20×20 grid. Zero change is an explicit strong control.
The target has no observed interior points and no condition labels at inference.

Use 50 observations of the main scalar, then acquire one buffered history at
each of five new locations (25 scalar values). There are six site sets, two
spans and four channel assignments. The main field is pressure or buoyancy.
Velocity is recorded natively. The paired assignment alternates radial and
tangential coordinate axes, reading one component per location and time.
The 48 blocks are distinct. Each trajectory is processed independently.
The budget is a count of scalar samples. Sensor installation, historical
buffering, equipment cost and time-to-measure are outside this model.

## What is learned

1. [laws.py](laws.py) constructs a joint Gram matrix for each of 32
   spatiotemporal hypotheses from finite trigonometric features. The sample
   geometry includes coordinates, frame index and type. A diffuse intercept
   is removed per observed field. The dictionary fixes nominal speeds and
   spatial spectra. Pressure–velocity phase and transverse couplings are
   hypotheses. There is no claim of recovering a PDE or estimating sound
   speed in physical units.
2. [policy.py](policy.py) forms a pilot-weighted forecast of reduction in
   conditional center variance. On the source split it evaluates the realized
   gain of every action using a fixed analytic reader. A kernel regression on
   pilot similarity learns a correction to standardized relative utilities.
   This uses matched counterfactual readings from source archives. The fitted
   action score is a surrogate for the final neural reader, not its exact
   expected risk. Choice is restricted to the stated menu.
3. [model.py](model.py) learns coefficient-specific weights on seven candidate
   changes plus zero, with a second copy of the first proposal on the Direct
   arm. Each candidate has a fixed spatial cosine representation. Shared law
   evidence, disagreement and observed increments inform these weights.
   The Transport ablation replaces the duplicate with a learned propagation
   proposal. Plain predicts coefficients directly. Global shares logits.
   The neural controls use the same samples and take an analytic prediction
   as a residual starting point or pool analytic candidates. Grid networks
   learn a sensor embedding before interpolation. These are adaptations to
   sparse mixed inputs and do not reproduce external leaderboard recipes.
4. [calibration.py](calibration.py) fits an independent shrinkage factor for
   each coefficient by matching its descriptor against the same coefficient
   on source calibration trajectories. For normalized action a and truth d,
   with positive weights w, the bounded least-squares solution is
   clip((Σ w a d + λ)/(Σ w a² + λ), 0, 1). The regularizer λ = 0.002 pulls
   the factor toward 1. A separate empirical score estimates the chance that
   a reduces squared error relative to zero. Compare its Brier score against
   0.25 and its within-coefficient ranking against realized improvements.
   The score is evaluated independently. Direct.Cal uses shrinkage itself,
   with no post-hoc probability threshold. Source calibration is not a
   guarantee in a held-out family.

## Reproduce

Use the repository environment with PyTorch, NumPy, requests and h5py.
Set PYTHONPATH to the checkout root. Training needs CUDA graph capture and
fused AdamW. The shell scripts assume Linux with flock and a shared folder.
Use a separate curator directory outside RUN.

~~~bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -s observatory/h13 -t .
python -Bm observatory.h13.acoustic DEST --fast
python -Bm observatory.h13.convection DEST/convection --fast
python -Bm observatory.h13.radiative DEST/radiative/fast
python -Bm observatory.h13.stage DEST RUN
for t in Acoustic RB Radiative; do python -Bm observatory.h13.prepare RUN "$t"; done
# Run these two commands on both nodes, using OFFSET=0 or OFFSET=4.
bash observatory/h13/run.sh RUN train "$OFFSET"
bash observatory/h13/run.sh RUN infer "$OFFSET"
# Only after both nodes finish
python -Bm observatory.h13.seal RUN
~~~

Record the printed PIN independently. After checking the digest, the curator
copies only the three response archives from each fast/labels/test.npz into
RUN/labels/Acoustic.npz, RUN/labels/RB.npz and RUN/labels/Radiative.npz
respectively. Compare two separate report directories from the same seal.

~~~bash
python -Bm observatory.h13.score RUN REPORT "$PIN"
python -Bm observatory.h13.verify REPORT "$PIN"
~~~

Public replay checks recorded update budgets, verifies checksums, and
recomputes paired contrasts from individual
errors. It cannot regenerate original fields or checkpoints from those tables.
Exact GPU update counts under a wall-time cap can vary across executions.
The 512-update result is the additional fixed-work comparison.

To verify the released tables without retraining, run from the repository root.

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -Bm observatory.h13.verify observatory/h13/results b8650bc05ae22705b299ddc5637fd849792b8da6eae67cdeb8c624eae9d8602c
~~~

With the curator archives available, the following separate analysis replays
the analytic reader on every action after the test seal has been opened.
Its hindsight choices must never be used to select a submitted policy.

~~~bash
python -Bm observatory.h13.value DEST observatory/h13/results VALUE_REPORT
~~~
