# H10 module 5 | Fixed-budget placement for interior change

The design question asks whether the same 75 measurements, taken at better
locations, can improve the signed change between two future fields in the
central 4 × 4 cells. Each deployment uses one preassigned layout of 15
stations outside the blind 10 × 10 square. All 15 stations are sampled at
each of five times. Coordinates are integer row and column pairs on a 20 × 20
grid. No station can have both indices in 5 through 14 inclusive.

## Data access and replay

Run from the repository root after generating the H10 source files.

~~~sh
python -B -m observatory.design ../work/h10_data
python -B -m unittest observatory.test_design -v
~~~

The design command reads the source manifest and the two non-target
families' train and validation archives per fold. Each archive digest must
match. It builds the six layouts on 384 source training trajectories, writes
them in row-major order to the corresponding JSON under the layouts
directory, then computes separate diagnostics on 96 source validation
trajectories. It never opens the query, label or private directories.
The Acoustic layout file applies unchanged to Maze. The CLI fixes one BLAS
thread and seed 129. The NumPy routines have no GPU requirement.

Training the placement methods has access to all 300 candidate exterior
positions on **source trajectories**. Only the Target method uses their
paired center labels for placement. At target inference, the measurement
budget applies independently to every layout. Predictions from different
layouts must never be combined. The design changes which values are
observed. To measure the algorithm effect, hold the positions fixed across
reconstructors. To measure placement, keep the reconstruction method and
training protocol fixed. A win under a different layout alone cannot
establish a better reconstruction algorithm.

## Six designs

|Key|Selection rule|
|---|---|
|H9|The exact 15 stations from the previous experiment, including its lattice symmetry.|
|Farthest|Starting at the first H9 station, repeatedly maximize minimum squared distance to the selected sites.|
|Random|One seeded sample without replacement from the 300 available positions.|
|PODQR|Find the 15 leading spatial modes of the source snapshot second moment and apply pivoted Gram–Schmidt to the transposed basis.|
|Variance|Greedy D-optimal design maximizing the log determinant of the source second moment plus 0.1 times the identity. Each addition conditions on all five values from each previous site.|
|Target|Add the five values at the site with the largest cross-fitted reduction in central change error under a regularized linear predictor.|

The two spectral baselines and Target use source training data centered by
each trajectory's final exterior mean and scaled by its exterior RMS around
that mean, floored at 1e-8. These design-stage statistics use the 300
candidate positions. Inference and validation must instead recompute their
normalizers from their own 15 sites. Variance is an observation-space
criterion. A high-variance exterior feature can be irrelevant to the center.

## Target score

Split the source training trajectories into two halves within each source
family. Assign all rotated and reflected views of a trajectory to the same
half. Pair the transformation of the exterior locations with that of the
target. Give the two families equal total weight and normalize the center
increments by their RMS within each half and source. This yields a
dimensionless design objective. Augmentation encodes a preference for
orientation coverage, which may hurt when gravity or another stable
direction is informative. No assumption of exact physical rotational
symmetry is required for the empirical score.

Let $X_S$ hold the five values at each selected source station, $Y$ hold the
16 signed changes, $G=X^\top X + 0.1 I$ and $H=X^\top Y$. Rows include the
square roots of the averaging weights. Train on the first half. Write
$B=G_{SS}^{-1}H_S$ and, for prospective station $j$,

$$
P_j=G_{SS}^{-1}G_{Sj},\qquad
W_j=(G_{jj}-G_{jS}P_j)^{-1}(H_j-G_{jS}B).
$$

In the other half with design matrix $V$ and target $U$, the change in the
fitted forecast from adding station $j$ is $D_j=(V_j-V_S P_j)W_j$. This
follows by solving the two block rows of the expanded ridge normal
equations. Its exact reduction in held-out squared error per center cell is

$$
g_j=\left(2\langle U-V_S B,D_j\rangle-\|D_j\|_F^2\right)/16 .
$$

Reverse the train and held-out halves and average the two scores. Repeat
until 15 stations are selected, including when all remaining gains are
negative. Solve all five-by-five candidate systems in parallel using second
moments. The test suite checks selected scores against direct refits. This
is a greedy choice under a linear surrogate. The repeated selection makes
the cross-fitted score optimistic for final reporting. No guarantee of
global optimality, physical identifiability or transfer follows from it.

## Validation interpretation

The independent source diagnostic in design_val.json is a single unaugmented
linear ridge fit per layout using only the 75 permitted readings, with
ridge 0.1 under mean-squared training loss. Report mean per-trajectory
central change RMSE in native units and relative gain over zero motion
separately for each source family. This probe is distinct from the final
learned reconstruction model. No source validation gain is used to replace
the selected stations.

All three Target layouts distinguish the opposing two-mode waves in the H9
example. Every non-H9 comparator also breaks that particular ambiguity.
There is no implied recovery guarantee on real trajectories.

A stress case occurs for the Variance layout in the CFD-excluded fold. Many
sites cluster along two sides. One acoustic training trajectory has a
selected-site RMS of approximately 9.7e-7 while the true center change has
norm 0.015. The normalized response is exceptionally large. The pooled
linear diagnostic consequently fails badly on both source families. Keep
these records and evaluate the identical normalization and robust loss
policy across all layouts. The fixed seed in Random supplies only one draw.
No conclusion about an expectation over random placements follows from it.
