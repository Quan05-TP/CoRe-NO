# H113 · Full historical adaptation under two budgets

[Architectures](control113.py) · [Main comparison](DEVELOP111.md) · [Policy](choose113.py) · [Each of the 144 fit paths](probes113/fits.csv) · [Validation](probes113/selected.csv) · [All opened scores](probes113/neural.csv) · [Means](probes113/macro.csv)

The six references share one history encoder interface, the exact H91 packet tape, the common proposal dictionary and all 20 past calibration tasks with H111. They are implementations for this measurement protocol. Their errors cannot be compared with scores for forecasting complete fields on an upstream benchmark. Each trained model produces a signed contrast on the same unobserved 16 cells. The recurrent model uses four spatial blocks per step. The graph and nonuniform Fourier models lift the measured and target sites. Perceiver uses a latent array and two cross-attention operations. The branch/trunk head contracts on target coordinates. The ridge model uses a learned kernel and seven conjugate gradient steps.

| Reader | Parameters | Steps in 162 s | Far 162 s | Far 24,576 | Far early | Near 162 s | Near 24,576 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fourier | 238,113 | 82,688 | .87263 | .85749 | .85749 | .43780 | .43750 |
| Graph | 276,777 | 62,608 | .86077 | .85951 | .85951 | .43512 | .43927 |
| Branch | 266,792 | 163,032 | .90904 | .85676 | .85676 | .44002 | .43372 |
| Perceiver | 282,281 | 77,504 | .90075 | .85828 | .85828 | .44863 | .43887 |
| Recurrent | 336,920 | 123,152 | .90766 | .85646 | .85229 | .44407 | .43309 |
| Learned ridge | 227,065 | 83,120 | .94517 | .88257 | .88257 | .45914 | .44025 |
| H111 | 179,342 | 43,984 | .97291 | .93462 | .91454 | .41879 | .41577 |

The 162 s column uses a common optimizer time cap per rate and seed. The corresponding average selected time is 161.91–161.97 seconds for H113. Preparation, compilation, held-out evaluation and checkpoint writing are outside the cap. Updates are rounded means at this time. Fixed uses exactly 24,576 updates of 64 pairs. Early selects among five checkpoints by independent source validation. These are three views of the same three-rate search with eight seeds. For **all** paths the tuples of training hash, validation hash, minibatch schedule hash, slot and seed agree between H111 and H113, with eight distinct tuples. The architecture sizes and output inference costs differ. Matching wall time and matching exposed samples answer different questions.

The large rates destabilize some Perceiver runs. Every finite loss is retained. For all three clocks the common source selection across seeds picks .00028 for Perceiver. A sweep on the opened studies cannot change it. Each of the six alternatives defeats H111 on the long gap. The same H111 leads these six on the time-selected short gap, but this is not the strongest over the entire historical pool. Source optimizer time is a poor policy for stopping on the long gap. The strong baselines with the same frozen H53 proposal as H117 are a separate experiment.

Selection SHA-256 `65cb77d175b47b063b3bbcc402fca7d1a38d3d6d8669a55bd5947781a873d878`. [Summary hashes](probes113/manifest.json) and archive SHA-256 `36dc891be88d55775f52b6a428ca1ddc5077cc569ab62295101d279b03534183`. All training, selection, numerical comparisons and summary generation ran on the cluster. The [opened panel restrictions](DEVELOP107.md) apply.
