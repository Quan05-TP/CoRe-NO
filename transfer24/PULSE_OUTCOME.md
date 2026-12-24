# What a high ordinary score conceals

**None of seven trained readers beats zero contrast on the pooled
responses to either width on either array under either budget.**
This is the [128-start intervention](INTERVENTIONS.md) with no
paired training. See [results](results/impulse/skill.csv) including all
comparators, distances in time, projections and power ratios, [paired
uncertainty](results/impulse/test.csv) and [fit costs](results/impulse/audit.json).
The separate [controlled training study](TRIAL.md) has a disjoint
generator stream and different final resolution mixture.

## Eight seeds

Ordinary is percentage reduction in mean per-window center RMSE against
persistence. Effect is reduction in squared error on paired signed
differences against predicting zero difference. The cosine is a
pooled dot product over observations and training seeds divided by
the corresponding norms. $r$ is predicted to true response power.
The last two columns are margins over the best competitor in **points
of ordinary skill**, with paired 95% intervals. The [nominated
reader](PAIRED.md) is Symmetric throughout.

|Array|Budget|Excitation|Ordinary|Effect|Cosine|r|Margin|Interval|
|---|---|---|---:|---:|---:|---:|---:|---|
|Long|6144|Broad|11.13|−2.30|.107|.086|.086|[−.378,.280]|
|Long|6144|Narrow|11.05|−6.06|−.005|.058|.090|[−.383,.281]|
|Short|6144|Broad|13.51|−10.68|.112|.209|.065|[−.655,.429]|
|Short|6144|Narrow|13.49|−11.00|.057|.155|.063|[−.654,.431]|
|Long|136 s|Broad|11.60|−2.27|.115|.093|.176|[−.455,.502]|
|Long|136 s|Narrow|11.51|−6.01|.003|.062|.176|[−.452,.502]|
|Short|136 s|Broad|14.29|−10.68|.129|.230|.017|[−.604,.267]|
|Short|136 s|Narrow|14.27|−10.81|.073|.168|.018|[−.600,.270]|

Symmetric ranks first by pooled ordinary RMSE, but the entire set
of intervals crosses zero. It wins against all controls on at most
four of eight individual seeds. The much worse counterfactual result
cannot be understood from the ordinary scores alone. For any predictor
and true contrast, squared skill as a fraction is
$2\sqrt{r}\cos(\theta)-r$. Multiplying predictions by a common scalar
has best possible retrospective skill of $\cos^2(\theta)$ for nonzero
norms, or zero for a zero forecast. Thus even the unattainable
post-hoc best amplitude at fixed direction is below 1.7% on these
eight rows. Increasing the magnitude alone can be harmful.

For the exactly hidden intervention, all seven models return **bitwise
identical** predictions for members with identical sensors, all eight
seeds and both budgets. Their pair contrast skill must be zero.
The squared conditional lower bound accounts for 7.06% and 7.36% of
Symmetric's ordinary MSE in this subgroup on the timed arrays. The
bound is conditional on the construction, not on public thermal data.

## Costs and replay

112 fits, 53.17–89.19 single-thread process seconds through update
6144, median 80.54. The timed comparison admits 9216 to 14336
updates, median 10240. The last admissible checks cost 132.69 through
135.98 seconds. Finishing the next check took up to 139.64 seconds
total and provided no later timed weights. Generating the intervention
blocks took 562.48 CPU seconds. This is a local CPU experiment.
All 1440 rows and 72 resampled comparisons replayed from
[the block arrays](results/impulse/pulse.npz).

~~~sh
python -Bm transfer24.contrasts OUT 8 NEW_FOLDER
python -Bm transfer24.contrasts replay transfer24/results/impulse
~~~
