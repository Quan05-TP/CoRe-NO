# Independent lake audit

This CPU-only retrospective study tests the value of one contemporaneous
shallow observation for temperatures at native depths strictly below 6 m
(depth coordinate greater than 6 m). The secondary target is deeper than
10 m. The central physical hypothesis is that selecting depth from source
out-of-fold deep-profile error adds value beyond a single globally chosen
depth. The preselected primary comparison is Target versus the best fixed
depth chosen using source validation, with the same reconstruction method.

The experiment is separate from H10's short-horizon dynamics. It uses the
same GlobalLakeBench-13K archive as earlier work. The archived 150 pilot
entities and every entity with a flagged original event, blind or European
holdout group are excluded. Ambiguous map labels and rounded-site joins are
excluded as in the historical 423 procedure. Reconstruct which source
entities were eligible for the old 423 panel using geometry alone. Keep
only its train and validation lake assignments for fitting and validation.
Use no 423 testing lake. Reserve for scoring the later profiles of entirely
different entities outside all three old 423 splits, with the same discovery
eligibility at lake level. The late records are reserved for scoring and
simulated one-probe deployment. This exercise does not establish a fresh
third-party holdout, since older archive-wide studies may have used the same
lake records under other protocols.

Select geometry before temperatures. Require a single site, no duplicate
group/site/day, no flagged site-depth violation, at least eight distinct
positive depths spanning at least 5 m, at least three depths beyond 6 m
and an observed depth within 0.5 m of each of 1, 3 and 5 m. Choose the
nearest candidate, breaking ties toward smaller depth. Use its first reading
at any repeated shallow depth. Average repeated target readings at exactly
the same deep depth. The measured temperature at an unselected candidate
never enters a given prediction. The same archived profile can furnish
counterfactual measurements for separate policies. They cannot be pooled.
Cost here means one scalar per profile. Price and logistics may differ by
depth. The selected depth may change between visits.

External covariates use location, elevation, annual phase, 7/30/90-day
mean air temperature, 30-day mean wind magnitude and the prior complete
month's shortwave radiation. Daily weather ends the preceding day. No
sampled profile maximum or target temperatures enter the placement policy.
These are historical weather reconstructions. Reconstructions also receive
the requested output depth.

All eligible source train profiles supply the three candidate readings and
deep responses. Fit a common histogram gradient boosting reconstruction
rule per action. Train both direct and shallow-temperature residual forms
and average their predictions for the prespecified Hybrid. Alternative
reconstruction controls are the two separate forms, ExtraTrees, ridge and
the unmodified shallow reading. The zero-reading controls are direct
boosting, ExtraTrees and ridge. A validation-selected model is an additional
comparison. Keep all individual results.

Select Target with three-fold out-of-fold source training errors grouped
by lake. Predict the difference in squared error at each candidate relative
to the 5 m action from pre-measurement covariates, using a regularized tree
ensemble. A constant action minimizes validation error among the fixed
1, 3 and 5 m choices. Other controls include random, the shallow candidate
with highest local conditional temperature variance, and a Gaussian
linear-conditional proxy maximizing predicted reduction in mean deep
temperature variance. The latter two use local source training analogues
in external feature space. All policies are chosen before revealing any
shallow test readings. Lock predictions before scoring deep test readings.

Aggregate squared errors equally across native target depths, profiles,
station groups and entities in that order. Take a square root at the end.
Paired 95% intervals use 10,000 resamples of lakes. Also resample connected
components of lakes sharing weather cells, and report a sensitivity subset
excluding every entity that shares any weather cell with source train or
validation. Intervals condition on the fitted source models. Supplemental
comparisons use pointwise intervals, with no familywise guarantee.

Run the stages in order from the repository root. Pass the same parameters
to both commands. The raw archive is user-supplied and stays local.

~~~sh
python -B -m observatory.lake freeze --raw <archive> --met <weather> --pilot <field-lake-dev.json> --out ../work/h10_data/lake
python -B -m observatory.lake score --raw <archive> --met <weather> --pilot <field-lake-dev.json> --out ../work/h10_data/lake
~~~
