# H136–137 · A completely identified response can have no signal

[Rank test](RECOVERY125.md) · [Integer search](geometry136.cpp) · [Independent verifier](coverage136.py) · [Coordinates](probes136/solution.csv) · [All restarts](probes136/search.csv) · [Finite experiments](finite137.py) · [Summaries](probes137/summary.csv) · [Per-shard totals](probes137/trials.csv)

This diagnostic changes the measurement design after H132. It does not change the public test, use its answers as training data, or supply a new public result. The integer search minimizes the number of uncovered target-to-sensor pairs, breaking ties by favoring repeated witnesses. Each design retains nine fixed pilot sites and 24 more exterior sites, yielding 33 signed increments. The 27 pilot and 48 additional scalar addresses are feasible in the original grid. This experiment uses increments only. The 16 unmeasured cells and gap stay fixed.

| Gap | Layout | Covered / 528 | Two or more witnesses | Distinct lags needed | Ambiguity rank | Radius range |
|---:|---|---:|---:|---:|---:|---|
|14|Dense|19|3|216|205|15.5–17.5|
|14|Complete|528|244|178|0|15.5–35.5|
|4|Dense|416|416|102|31|5.5–17.5|
|4|Complete|528|457|139|0|5.5–17.5|

Coverage counts every target-to-station pair. A witness is an unordered exterior pair with the same displacement up to sign. Rank uses the centered observation and output contrasts of H125. These feasible solutions have minimum possible uncovered count. There is no optimality claim for radius, repetition or predictive risk. The complete design at gap 14 uses additional spatial reach.

## Paired finite experiment

Stationary zero-mean Gaussian increments, one fresh query per realization, 8 shards of 1,024 independent draws per condition, common draws over the union of the arrays and target. The model sees raw exterior increments with known population mean zero. Only the target is spatially centered. The empirical covariance predictor averages raw second products by lag, inserts zero for unknown lags, and regularizes the observation block before inversion. The oracle knows the current covariance. The sign predictor knows both possible covariance models and their equal prior and includes the current input in its likelihood. A perfect sign guess cannot in general reconstruct the random residual.

Each additional independent replicate would require 66 readings at the same exterior sites. The table uses 20 such replicates, within the scalar cap but with different coverage and independence from the public histories. The 100-replicate sensitivity exceeds that cap. The continuous families vary scale, orientation and anisotropy. The wave covariance multiplies a Gaussian kernel by a cosine. Drift flips only the correlation sign between replicates and query. Errors are sums of centered RMS divided by the sum for the zero estimate, lower is better.

| Gap | Family | Dense oracle | Complete oracle | Dense fit or sign | Complete fit or sign |
|---:|---|---:|---:|---:|---:|
|14|Invisible, sign|.97742|1|1|1|
|4|Invisible, sign|.96612|.97014|1|.97041|
|4|Drift, sign|.96781|.97135|1|1.08544|
|14|Diffuse, empirical|.74818|.75539|1.24375|1.01469|
|14|Wave, empirical|.62903|.65723|1.06508|.97202|
|4|Wave, empirical|.45377|.47588|.78698|.87427|

For the binary family the only nonzero off-diagonal covariance is $\pm .42$ at the displacement from the H125 witness or its negative. At gap 14 the new array has **no** target link at this offset and no observed pair at that offset. The response is known exactly and equals zero. At gap 4 its sign accuracy is about .998 under transfer and .005 under inversion. Dense gives .5 in both cases. The two mechanisms suggest changing the design goal to expected improvement in the hidden response, accounting for both information about the law and remaining dependence on the target. These are controlled examples within a specified family.

[Search archive](probes136/manifest.json) `ec4da8d036dbfb81c155e2de5cc1cbda19fbd68ec0b0a973753940c07c645edd`. [Finite archive](probes137/manifest.json) `d8c9f983dbd63da2a4d3b865902a4d67ef294fc077c9cad445057ad350c9949b`. All runs and reductions used the cluster.
