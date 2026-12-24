# Secondary comparison groups for H21, H22 and H23

Set before opening the first of these three outcome files. This
supplements the locked primary tests. It cannot turn a failed primary
comparison into a successful one. The method in position zero is always
the prospectively selected one. No pooling over studies or averaging of
their training times is intended.

Use [analysis_report.py](analysis_report.py) with the trial number,
a published result directory and a fresh destination CSV. The calculation
needs only NumPy, Python 3.10 or later, cluster.npz, design.json and
main.csv. The script checks the digest and the full-roster point estimates
in all designs. [Synthetic tests](test_report.py) include an example
where the best fixed design uses the nominee itself.

```sh
python -m assay23.analysis_report 21 observatory/h21/results families21.csv
python -m unittest assay23.test_report
```

## Questions

* Does the rule beat an unchanged field (Hold), and does it beat Trace?
* Does it beat the lowest mean risk over included standard neural
  estimators, including their direct and adapted variants when present?
  There are 16 in the first two experiments and six in the last one.
  These are the implementations in this repository. They do not
  exhaust all published algorithms, settings or tuning budgets.
* Does it beat the best of the 13 analytical estimators, including
  Hold and Trace, or the union of the analytical and standard neural
  groups (conventional)?
* Does the advantage survive against the common historical family
  of Flow, Dispatch, Opening, Dual, Arrival, Passage, Caustic,
  Shelter, Rim and Transfer variants present in this trial (lineage)?
* What happens against **all** alternatives, including other recent
  research models and ablations? This is the registered competition.
  Only its original protocol specifies the official pass rule.

For a given design, compare the same matrix of observations for every
competitor. The expanded contest always keeps the primary on the pilot
policy and allows competitors the pilot or either fixed layout.
In the all-methods expansion also include the two static versions of
the nominee as opponents. A fixed layout costs the same number of
measurements but may contain different readings.

## Interpretation

Report the percentage reduction of mean cluster RMSE relative to
the lowest mean in each family. Preserve original panel weights when
averaging percentages. Use paired multinomial resampling of entire
clusters, once holding seeds fixed and once jointly resampling the
eight seeds. Use the same seed weights across panels, methods, layouts
and checkpoints. Select the lowest-risk rival anew in each draw. Use
10,000 draws and marginal percentile ranges from 2.5% to 97.5%.
This secondary Monte Carlo stream is independent of the primary
report. Near a tie, selection of a minimum is nonregular. These ranges
are sensitivity summaries with no simultaneous coverage guarantee.
Use the registered report for decisions.

Separately count clusters beaten against the **fixed** best-mean rival,
seeds beating their own **reselected** strongest rival, and the range
of gains after deleting one whole cluster and reselecting. This makes a
result driven by a single event visible, including in small panels.
The macro row has no invented seed or event count. A positive weighted
average does not imply success across physical systems. The summaries
say nothing about why a model won or whether a target is identifiable.
