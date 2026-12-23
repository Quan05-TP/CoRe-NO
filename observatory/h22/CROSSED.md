# Crossed excitation and material

## The experiment

A training block independently constructs two excitations and two media.
Use the same grid and observation clock within each block. Changing
excitation at fixed medium is observed twice. Changing medium at fixed
excitation is also observed twice. The four trajectories and all their
spatial views stay on one split. One cell is $(X_{ij},Y_{ij})$. Here $X$
is a 75-value exterior trace and $Y$ is the vector of signed increments
at depth. On the four corners fit

$$
D(A(X_{ij}),B(X_{ij}))\simeq Y_{ij},\qquad
D(A(X_{i,1-j}),B(X_{1-i,j}))\simeq Y_{ij}.
$$

The second computation has no path to the held corner's observation.
The two inputs do not enter an unrestricted concatenated network.
The response is an excitation expanded in complex transverse pairs.
A learned material code rotates each pair and applies two
conditional phase shifts and two positive magnitudes. A coherent
[space-time propagator](../h20/carrier.py) transports both
quadratures to all interior depths. Its generator is common to the
four corners. Training backpropagates the crossed loss into the
same encoder and decoder used for a single case. At deployment
$A$ and $B$ use just **one** trace. No paired observation or source
index is available. The gain of the source reading uses its own
exterior scale. The crossed comparison rescales both prediction and
target by a common block-level exterior scale in the loss only.

[Model](exchange.py) · [Jacobian checks](tests_exchange.py) ·
[Early historical screen](screen.py)

## Identifiability limit

In an ideal crossed problem write $X=F(S,M)$ and $Y=H(S,M)$.
The independent-donor version samples $(S,M'),(S',M)$ where
$S,S',M,M'$ are mutually independent. Write $U=F(S,M')$,
$V=F(S',M)$. If independent copies give exact reconstruction with
zero crossed error, then for almost every pair of excitations
drawn conditionally on $U$, their response functions agree for
almost every $M$. Indeed, given $U,V$ the posterior of $S,M$
is the product of their conditionals on $U,V$. A deterministic
decoder fixes $H$ almost surely under that product. Draw two
excitations from the first conditional with the same medium
from the second. Their two responses agree. Integrate over $V$
to recover the original medium marginal. The same argument
holds with the roles exchanged. Conversely if both conditional
classes agree in this sense, two conditionally independent draws
of $H$ given $U,V$ coincide almost surely by changing one factor
at a time, so a measurable predictor exists (standard Borel spaces).
This characterizes recovery of response classes, with no uniqueness
claim for the latent codes or efficiency claim for a trained network.
For vector squared error, the mean conditional dispersion
$E[\mathrm{tr}\,\mathrm{Cov}(Y\mid U,V)]$ is the irreducible
risk. For mean per-trajectory RMSE the optimal center is a
conditional geometric median.

The local perturbation blocks below have dependent donor pairs.
The product assumption in the argument is an idealization. Also,
zero crossed error would apply on the independent product of
donor observations. It need not extend to the diagonal $U=V$
of a continuous distribution without regularity. Even the correct
posteriors inferred from a single trace can have **dependent**
excitation and medium. This is why the single-trace loss stays in
the objective and why a crossed score alone cannot establish transfer.

## Simulation bank

* [Waves](crosswave.py). Independent implementation of leapfrog
  propagation with fourth-order interior differences and outgoing
  boundary approximation. Excitation changes the Gaussian sources,
  material changes wave speed. Stratified and smooth priors are
  motivated by [Poseidon B.2.10–11](https://arxiv.org/html/2405.19101v2#A2.SS2.SSS10)
  and the earlier [empirical moments](../h19/NUMERICS.md).
  Use 80, 100 and 120 point grids. First four files in each
  family are disjoint development, calibration, design and
  confirmation. Files 4 through 67 are training. For each
  family there are 16,384 four-cell blocks in training and
  256 per other split. Compare to [independent stepping](tests_cross.py).
* [Heated 2D convection](crossheat.py). Use the
  [wall lift](../h16/heated.py) on four grids. Each block
  has two wall drives, one material at Ra=2,000,000 and Pr=1
  and one disturbed. Both experience identical sampling times.
  Compare to the [Dedalus specification](https://huggingface.co/datasets/ajthor/rayleigh-benard-pi-dedalus/blob/5ad3044ec6c272410b3ed868a2699dcc91bf17e0/rayleigh_benard_dataset.py).
  Simulations do not read archival trajectories or timestamps.
* [3D convection](crossslab.py). Use the [projected slab](../h19/plumes.py)
  with two initial disturbances, one material at Ra=2500 and Pr=.7
  and one disturbed. Every 3D block has eight disjoint views and
  one deterministic assignment to a fold. Keep the entire block
  together. The [data card](https://huggingface.co/datasets/tmarkmann/dataset-rbc-fno)
  lists dt=.01. We verified the 3D train archive has a separate
  **file attribute** dt=.5, 1,000 stored frames over a length of
  500. The [current generator](https://github.com/HammerLabML/RBC-Gym/blob/main/scripts/create_dataset_3D.py)
  likewise records a .5 free-fall interval but has a different
  episode length. Most simulations use a .5 interval. Perturbed
  intervals round to the closest substep. This is an approximate
  simulation prior with no claim of identical solver settings.

Run one CPU thread per process. Simulation cost is incurred once
and the same bank can be provided to every method. Training
and scoring are separate from all earlier prospective tests.

~~~sh
python -Bm unittest discover -s observatory/h22 -t . -p 'tests_*.py'
python -Bm observatory.h22.blocks wave BLOCKS 0 68
python -Bm observatory.h22.crossheat build BLOCKS 0 1056
python -Bm observatory.h22.crossslab build BLOCKS 0 416
python -Bm observatory.h22.resolvable slab BLOCKS HOME/resolved
python -Bm observatory.h22.resolvable others BLOCKS HOME/resolved
python -Bm observatory.h22.blocks audit HOME/resolved strata/68 bumps/68 bumpforce/1056 slab/416
~~~

Follow the [registered correction](RESOLVABLE.md) of duplicate pilot
histories before auditing. The original BLOCKS directory is retained
for replay of the diagnostic screens. Only HOME/resolved may supply
the [full comparison](RUN.md).

### Disjoint evaluation ledger

The [release](reserve.py) succeeded for the new [cohort](HISTORICAL.md)
of 928 evaluation queries, with 480 new wave initial hashes,
240 drivers and 26 volume starts. These are additional cases
from four known archive conditions. They are custom held-out
parts of the original training splits.

|File|SHA-256|
|---|---|
|Cohort|4979cc7e8929bbb58717fe06cce9f2a66737407ca4f3574cf7da68c1233074a0|
|Exterior table|66039ba3d00e45d062663e1501cf2cd897251de296493280d5bc82b16a5c3be2|
|Manifest|56dd2bd6bc37fd37e15eb35609e4af7413d7b8775399b032933672f8b0ffa244|


### Independent check of the three-dimensional temperature channel

[Verification routine](initial.py) · [50 records](initial.json).
The [data card](https://huggingface.co/datasets/tmarkmann/dataset-rbc-fno)
and the authors' [Field3D enumeration](https://github.com/HammerLabML/RBC-FNO-Surrogate/blob/main/src/rbc_fno_surrogate/data/dataset.py)
give different channel orders. The latter sets T=0. Their
[normalization](https://github.com/HammerLabML/RBC-FNO-Surrogate/blob/main/src/rbc_fno_surrogate/data/datamodule_3d.py)
also assigns a mean of .5 to the first channel. [Earlier work](../h18/DATA.md)
confirmed this in the official test split. We repeated that physical
check on the initial state only of **all 50** train starts, including
the 26 reserved here. Every re-downloaded compressed body and channel-0
tensor matched its original hash. No training or scoring input changed.

Take the horizontal mean at each height. Compare it to
$1-(z+0.5)/32$ with $z=0,\dots,31$. The largest absolute difference
on channel 0 across 1,600 height levels is 0.000673 or less.
All 250 other channel/start combinations have maximum differences
of at least 0.9838. Only channel 0 passes the predefined tolerance
of 0.012 across all starts. A channel misidentification therefore
does not explain any statistical gap between the simulated
temperature and this archive.

~~~sh
python -Bm observatory.h22.initial PREVIOUS_ARCHIVE CURRENT_ARCHIVE CHECK.jsonl
~~~
