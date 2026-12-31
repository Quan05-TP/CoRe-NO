# H130 · Equal decision training for full-history readers

[Protocol](PROTOCOL132.md) · [Inference](read132.py) · [Decision fit](train130.py) · [Objective](RECOVERY129.md) · [Matched source training](DEVELOP118.md) · [Checks](wrap130.py)

## Budget accounting

Every H117 or H118 reader has one calibration with the same spatial proposals, fitted state, observation tape, objective and optimization schedule. This experiment has 12 reader identities, one frozen H53 alternative, and seven refitted interventions. Give one vote to each replicate and each study. A policy is applied separately from other policies. Each has 11,349 parameters and uses 384 updates at .0027 of 192 examples, or 73,728 sampled requests. For each training replicate the truth, normalization, probabilities and draw digests in all 54 fits agree. Eight replicates give 432 fits. Three controls with no varying source clock reuse the same policy in all clocks. Calibration times of the time-clock fits range from 1.68 to 5.09 seconds per CPU worker with a median of 2.49 s. The nine training studies supply all the calibration gradients. In particular there are no gradients from the three development challenges or the H106 or H132 test studies.

The [source accounting](probes130/source.csv) covers 24 trained readers at three source selection clocks. The shared optimizer cap is 162 seconds per replicate and rate. The means for the selected time checkpoints range from 161.83 to 161.97 s. The fixed clock has exactly 24,576 updates. Each model receives three rate trials at each of eight seeds. The H111/H113 group and H117/H118 group each have matching training and validation streams internally. All four groups share index draws. Frozen H53 preprocessing is added for H117/H118. Time-clock paths can stop at different points on the shared tape. Checkpoint selection, preprocessing, evaluation, full rate search, learning the H53 prior and deployment have additional costs.

[Per-fit ledger](probes130/ledger.csv) · [Per-replicate scores](probes130/risk.csv) · [Test-time changes](probes130/changes.csv) · [Diagnostics](probes130/info.csv) · [Aggregate](probes130/aggregate.csv) · [Weights manifest](probes130/weights.json)

## Results before new public scoring

All entries below are adapted. The challenge columns use Arena, Drop and Vortex, held out from calibration updates but already opened in earlier research. The last column covers nine studies used in the calibration loss. Use a ratio of sums of centered change RMS per panel. Lower values are better.

| Method | Far time | Far fixed | Far early | Near time | In-sample far time |
|---|---:|---:|---:|---:|---:|
| Current117 | .954080 | .953498 | .953776 | .612964 | .643551 |
| Fourier118 | .953981 | .954433 | .954433 | .613878 | .641259 |
| Graph118 | .953592 | .954171 | .954171 | .613253 | .640704 |
| Branch118 | .954575 | .954349 | .954349 | .613635 | .642397 |
| Perceiver118 | .953389 | .953855 | .953855 | .613757 | .642267 |
| Recurrent118 | .954373 | .955849 | .954851 | .613785 | .642371 |
| Ridge118 | .953783 | .954515 | .953990 | .613935 | .643490 |
| H53 | .955242 | .955242 | .955242 | .613458 | .642952 |
| OmitRead | .952735 | .952735 | .952735 | .614241 | .638904 |
| OmitLaw | .956106 | .955903 | .955813 | .614498 | .800309 |
| OmitBoth | .953686 | .953686 | .953686 | .616160 | .806343 |
| Wide | .952958 | .953420 | .953423 | .614275 | .645798 |

At gap 14, Current117 beats all six similarly adapted H118 algorithms on the fixed clock but loses to four on time. OmitRead is stronger than Current117 on every long-gap clock. OmitLaw increases error by .156758 in the calibration studies and by only .002026 on the three other studies at the time clock. A benefit on the calibration loss is not evidence of generalizable dynamics. None of these comparisons changes the frozen test.

Decision selection SHA-256 `93b965d3d2558ca5ea9d1708b101fde498b5f55bcb9fd7af63817f44c130719a` and [summary digests](probes130/manifest.json). Cluster archive SHA-256 `988cd6a773ea54d51d370005a74c7431915b7862fbbf7660599556d70cbb9acc`.
