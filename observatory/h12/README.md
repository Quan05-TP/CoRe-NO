# H12 • Which changes can we recover, and where should we measure?

[八卡正式结果与观测价值审计](RESULTS_ZH.md) · [Audit](results/audit.json) · [Panel estimates](results/contrasts.csv)

[Protocol](PROTOCOL.md) · [Trajectory selection](DATA.md) · [Acquisition derivation](POLICY.md) · [Previous experiment](../h11/RESULTS_ZH.md)

For a new trajectory the only measurements are five frames at ten exterior sites,
followed by the same five buffered frames at five further exterior sites. The target
is the difference between the next two frames inside the central 4 × 4 cells.
The acquisition problem assumes a historical buffer at the additional sites.
The training library includes many layouts of each source example and its full
response. Each fold excludes all source examples from the evaluation family.

## Model and limits

Use an orthonormal 2D cosine basis for center change. In each coordinate, combine
seven explicit proposals and a learned transport proposal. The latter consumes
relative positions, readings and increments. The candidate library is finite.
The zero-change action is always available. The rest of the field and center
midpoint stay at the common spectral prior. This targets changes at the center.
It cannot fix an erroneous midpoint, prove the true modes have been identified,
or improve the outer region beyond that prior.

For candidate coefficient a and truth y, the gain over zero under squared loss is
2ay − a². Regress this gain and classify whether it is positive on source folds.
If weights sum to one including zero, the gain of the mixture is the weighted
mean of gains plus the weighted variance of a. This algebra gives the diagnostic
estimate in [infer.py](infer.py). Estimates can be biased under shift or because
of clipping. Routing weights do not represent calibrated probabilities.
The training objective optimizes a relative error, whereas the primary endpoint
uses trajectory RMSE. Optimizing expected squared error need not optimize either.

[score.py](score.py) compares upper and lower halves of each predicted score
**within the same coefficient and seed** across trajectories, splitting median ties.
It also evaluates sign loss before and after acquisition using a common analytic
reader, independently of the learned method. Only the matched 75-reading arms
qualify for the primary comparison. The best layout among a finite set is a
proxy choice for the assumed law mixture. It need not be globally optimal.

## Controls and compute

The baseline envelope includes 19 analytic controls plus six neural controls
with Updated, Selected and Guard delivery. These are 37 outputs, with possible
ties. They are implementations for this protocol and do not exhaust the literature.
All neural readers have the same source batches, update cap, validation schedule
and scalar selection criterion. Analytic controls keep their legacy layout-wise
validation criterion in observatory.inputs. Pool sees identical moment features,
with no learned transport, and H11 is refit under this experiment's schedule.
The eight seeds are paired. Time excludes warmup, validation, feature preparation
and deployment. The model-only prediction timings use a single synchronized batch.
Do not infer equal end-to-end cost. Updated uses the best trained checkpoint even
if Selected falls back. See updated_clock and updated_steps in compute.csv.

## Reproduce on two four-GPU nodes with shared storage

Run inside the repository with the dependencies of [H11](../h11/README.md).
Generate the isolated H12 dataset using [DATA.md](DATA.md). Put only source/,
queries/ and selection.json in a fresh shared directory RUN. From the project
root, use a Bash shell with PYTHONPATH set to the project root.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s observatory/h12 -t .
for f in Acoustic RB CFD; do python -Bm observatory.h12.prepare RUN source "$f"; done
for t in Acoustic RB CFD Maze; do python -Bm observatory.h12.prepare RUN query "$t"; done
# Set OFFSET to 0 on the first node and 4 on the second.
bash observatory/h12/run.sh RUN train "$OFFSET"
bash observatory/h12/run.sh RUN infer "$OFFSET"
# After both inference jobs have succeeded
python -Bm observatory.h12.seal RUN
~~~

Record the printed digest independently as PIN. Verify it before copying labels/
to RUN. Only the score process requires response access. Run the score command
twice in separate new directories and compare audit.json. Public verification
checks hashes and reruns all paired comparisons from archived trajectory errors.
It cannot check raw field predictions without access to the original run.

~~~sh
python -Bm observatory.h12.score RUN REPORT "$PIN"
python -Bm observatory.h12.verify REPORT --pin "$PIN"
~~~
