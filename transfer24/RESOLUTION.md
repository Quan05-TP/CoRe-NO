# What the inverse can resolve

For the heterogeneous branch the [two propagation grids](MESH.md)
make independent mistakes about the source and medium. A useful
geometric question is whether a change in the requested field is
strongly coupled to a *measurable* difference. Use the same coordinates
in both grids, a prior on source and speed coordinates and the
linearization on the original grid. For row Jacobians $J,K$ of
the exterior and destination values, compute

$$
 C=K^\top K,\quad
 C_0=K^\top(I+JJ^\top/\sigma^2)^{-1}K,\quad
 G=L^{-1}(C-C_0)L^{-\top},\quad LL^\top=C+\eta I.
$$

For positive $\eta,\sigma$ the symmetric matrix $G$ has all eigenvalues
in $[0,1)$. One way to see this is to diagonalize $JJ^\top$ and apply
the congruence by $K L^{-\top}$. The prior squared length conditioning
on linear noisy measurements is reduced in this metric. The resolution
of a proposed vector $d$ is evaluated along $L^{-1}d$. Test the
response of $L G L^{-1}d$ and $L G^2 L^{-1}d$ to a change in numerical
scale, a change after re-estimation, and disagreement between two
estimates. These are geometric features of the local fitted surrogate.
They are **not** guaranteed posterior variances for unseen physics.

Separately compute a phase-change diagnostic. For the complex
four-sample quadrature of a trajectory on two grids, let $a_z,b_z$
be the amplitudes at position $z$ after a soft unit normalization.
The cross-ratio

$$
 b_f\overline{a_f}\overline{b_n} a_n
$$

cancels a phase offset shared by the near and far ends. Recover the
in-phase and quadrature corrections for the mapped endpoint, separately
for a grid change and subsequent optimization. The control shuffles
only the near reference by fixed reversal across receivers and faces.
The construction is [here](resolvable.py). None of the paths used
for this diagnostic are observed inside the hole.

## Development results

Same 256 simulation check examples as [the prior report](CONTROLS.md).
At 2304 fit examples, relative power .5, six reweightings, penalty .001
for long and .0001 for short, percentage decrease in mean central RMSE
relative to zero is

|Layout|Stack|Spatial|All|Response|Transport|
|---|---:|---:|---:|---:|---:|
|Long|28.787|31.649|31.714|32.494|32.570|
|Short|26.173|27.856|27.993|27.688|27.939|

Next reduce to 1344 fit examples for an exploratory ablation.
Penalties .002 long and .0003 short. The first column is the
previous joint reader. The second uses both sets of conditional
directions at the two resolutions, the third adds local resolution.
The last two add the near to far phase change with reversed and
matched reference respectively.

|Layout|Transport|Merged|Resolved|Wrong|Total|
|---|---:|---:|---:|---:|---:|
|Long|32.581|32.757|32.761|32.701|32.676|
|Short|27.642|28.435|28.892|28.649|28.625|

The extra phase-change terms lost to a destructive control on both
layouts. They give no basis for claiming the network has learned
relative phase. Even the geometric improvement over the multi-grid
control is tiny on the long array. The change of the heterogeneous
inverse budget in this table is solely a change of simulation sample
count. The same covariates are used in each row.

~~~sh
python -Bm transfer24.refraction OUT 2304
python -Bm transfer24.resolvable OUT 1344
~~~
