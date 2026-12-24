# Common computation and development comparisons

The [receipt verifier](receipts.py) binds the two input-only runs to
the same [4990 challenges](COHORT.md). There are 52 packets per run.
It checks all checkpoint digests in all eight replicates. The first 16
readings are the entire policy input. The decisions **and** their scores
must match between the two arrays for both policies. These checks passed
before assessment. Keep the fixed reader bank and the preceding simulator
studies distinct. All times below are single-process CPU seconds.
Each cost is charged in full to every reader using the bank.

|Layout|Policy and prior|Inversion|Additional pursuit|Fine|Four trained nets per seed|
|---|---:|---:|---:|---:|---:|
|Long|3.88|1097.78|279.36|732.88|310.88 to 370.71|
|Short|3.95|1599.02|176.58|749.11|319.67 to 389.16|

The nets cost at most 117.72 seconds individually including development.
The fit simulation cost, creation of its inverse bank and final reader
time are additional. No reported cost is a GPU estimate.

### Simulation scale comparison

[Resolution](resolution.py) decomposes 16 actions into a constant, two
single-axis components and the interaction by orthogonal projection.
The mean of four networks, each averaged over orientations, is the
common predictor below. Over eight seeds on [used check simulations](INNOVATIONS.md)
there are 64 coarse and 128 fine starts, with four cutoffs apiece.
The fine starts share a background within each draw of four.

RMSE is percentage reduction versus predicting no change, averaged
after calculating each seed's reduction in mean window RMSE. Remaining
columns are **squared-error** skill in percent relative to a zero
prediction of each component. A near-zero true component can have a
large effect on its own percentage and little effect on RMSE.

|Window and grid|RMSE|All|Mean|Changes in z|Changes in x|Interaction|
|---|---:|---:|---:|---:|---:|---:|
|Long coarse|18.97|25.34|26.68|16.35|33.36|10.24|
|Long fine|17.59|26.88|38.25|10.12|33.47|8.87|
|Short coarse|22.87|30.57|24.21|20.45|42.47|14.30|
|Short fine|22.35|34.68|48.79|15.88|41.98|13.36|

Interaction remains difficult. On short fine, the individual model
trained with omitted measurements and profile supervision reached
22.56 RMSE reduction, above the simple pool. Auxiliary velocity
targets, masking or ensembling alone do not establish a breakthrough.

### Testing shared propagation

A [quadrant model](quadrant.py) evaluates all four reflections with
the same weights. Each call supplies the nearest quarter of the strip
in a common orientation. A head uses changes incident on that face
at different scales, lags and transverse offsets. It predicts their
mixing coefficients jointly with unresolved forcing. In the negative
control the carrier order alone is reflected, so learned weights
retain access to the original readings. In the removal control force
the head to use only the carrier for the core. On the combined check
data, one seed and 4096 updates of 32 trajectories per model gave

|Layout|Free|Incoming|Reflected|Only core supervision|
|---|---:|---:|---:|---:|
|Long|16.42|16.68|16.74|15.82|
|Short|21.43|21.31|21.62|20.30|

On short, removing unresolved forcing reduced the gain to 19.57.
These single-seed differences fail to show a benefit of correct
direction. A model with data-dependent weights can undo a reflection.
The [second trial](characteristics.py) instead ties delay coefficients
across three transitions and compares restricted directions of travel.

### Wave control

On the first **576** fit simulations train the [conditional reader](refraction.py)
for the [fine grid](MESH.md). The first column uses global stacking.
The second uses fit, alignment, modal evidence and spatial derivatives.
The third controls with time derivatives and nuisance projections.
The fourth adds spatial and phase correction directions. Values below
use the same penalty .01. See the command for all three penalties.
The check rows were used for development.

|Layout|Stack|Spatial|Response|Transport|
|---|---:|---:|---:|---:|
|Long|28.25|30.95|31.77|32.01|
|Short|26.01|27.14|27.06|27.08|

The full response on long wins this small screen. Its advantage
over the simple spatial control disappears on short.

~~~sh
python -Bm transfer24.receipts OUT
python -Bm transfer24.resolution OUT 8
python -Bm transfer24.refraction OUT 576
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.quadrant OUT "$mode" 4096 783971 Free Filter Flip Quarter Detached Displaced
    python -Bm transfer24.characteristics OUT "$mode" 6144 68353 Free Bands Balanced Exchange OneWay Reverse TwoWay Wrong NoFlow
done
python -Bm unittest transfer24.test_characteristics
~~~
