# Reproduce Frontier

The public [result](FRONTIER_RESULTS.md) contains scores, 8-seed tables, and checksums. None of the commands below needs to run to read them. The full rerun requires access to the pinned sources, the earlier manifests and an eight-GPU Linux environment. The [earlier instructions](RUN.md) describe data custody and the project runtime. Keep the public pilot, extra observations and answers in separate directories. Do not reuse a production directory or authorize a new evaluation with stale hashes.

Use an empty shared directory as the working directory with the repository on PYTHONPATH, one A800 visible per GPU process and CPU thread counts set to one. Python modules run with `python -Bu -m reach53.<module>`. For a row with eight lanes run the command once on each lane with $i from 0 to 7. Capture stdout and stderr in the indicated directory's lane$i.log. Use a barrier after each row. The reader and policy code checks for completion markers and for A800 devices. Generate each training bank on this machine, even if a matching receipt has already been published. Each subsequent evaluation must use the new run's receipts.

## Preparation and training

1. Create the source and scratch directories. In each of eight lanes call `reach53.aperture_source.materialize(Path("aperture53a/source"), i, stage)` for both stages 0 and 1 after calling `reach53.budget.configure()`. At the end of the source job print `end` and the lane number separated by a single space, as done by the training modules. Place these completion logs in aperture53a.
2. Run the table below. The first three fits use only simulator draws. The simulation in field54a belongs to the held data. On two additional CPU workers, run `frontier_data retrieve field54a $j` concurrently with j = 0 and 1. This requires HTTP range support. Leave failed rows pending until the exact original rows are available.

| Eight lanes | Module and positional arguments |
| --- | --- |
| forge53a | `frontier_source forge53a $i aperture53a` |
| reader54a | `frontier_fit reader54a $i forge53a aperture53a` |
| rays54a | `frontier rays54a $i forge53a aperture53a reader54a` |
| rolls54a | `frontier_data simulate field54a $i rays54a` |
| value54a | `frontier_train value54a $i rays54a aperture53a forge53a reader54a rolls54a` |
| sim54a, diagnostics only | `frontier_validation sim54a $i rays54a aperture53a forge53a reader54a value54a` |

3. The historical root $history must contain the earlier source receipts consumed by [history](horizon_split.py), including the H53 panels and earlier hashes. Use the earlier APERTURE split as split53a. Its manifest SHA is checked in [frontier_data.py](frontier_data.py). Missing evidence makes the novelty check unavailable. Run `frontier_data split field54a $history split53a pilot54a extra54a answer54a split54a`. Check eligibility and save the SHA-256 of split54a/manifest.json as $S.

## Release order

* Run `frontier_orders orders54a $i pilot54a value54a` on all eight lanes, then `frontier_orders orders54a lock pilot54a rays54a reader54a value54a` once. Commit the SHA-256 of orders54a/locked.json as $L before making extra54a available to the forecast jobs.
* Run `frontier_forecast fore54a reader $i orders54a $L pilot54a extra54a rays54a reader54a` on all eight lanes. For j from 0 to 4 use `frontier_forecast fore54a reference $j orders54a $L pilot54a extra54a` on CPU with logs fore54a/linear$j.log. The evaluation harness calculates every action for counterfactual scoring. The reader sees exactly one purchased block per call.
* Run `frontier_forecast fore54a seal orders54a $L pilot54a extra54a split54a/manifest.json`. Commit the SHA-256 of fore54a/sealed.json as $H before releasing answer54a to scoring.
* Run `frontier_score reduce $i . $S $L $H` on eight lanes with logs under reduce54a, then `frontier_score stats $i . $S $L $H` with logs under risk54a. Finally run `frontier_score report 0 . $S $L $H` once. Read brief54a/decision.json before interpreting any comparisons.
* The optional post-score [audit](frontier_audit.py) pins the original prediction seal. For a new run explicitly pin the new committed seal in a separate copy, then run `frontier_audit decomp54a $i .` on each lane and `frontier_audit decomp54a collect .` once. Preserve the original audit unmodified.

The actual hashes can be verified directly from the committed [proof files](report/frontier/proof). Different timer boundaries and hardware loads can yield different weights and prediction hashes on a rerun. The fixed-step table distinguishes that source of variation. Do not promote any subsequent exploration on the released answers to a fresh test.
