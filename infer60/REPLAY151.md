# H151 · Development replay and decision failures

[Method and training](DEVELOP145.md) · [Replay](dev151.py) · [All 22,080 scores](probes151/all.csv) · [Panel results](probes151/panels.csv) · [Diagnostic values](probes151/diag.csv) · [Inference timings](probes151/speed.csv)

The six previous systems were opened earlier and play no part in the prospective H149 verdict. The trained readers were selected using source validation. Each uses the same nested holdout transformation as the prospectively registered method. Four of the protocols below reflect two distances and two training budgets on the same records. None is an independent replication of another.

## Results

Each number is an equal mean over the eight individual replicates with no ensembling. The same set of 115 columns is used for this diagnostic at either distance and clock. A lower ratio of centered RMS sums indicates better reconstruction. The most favorable comparator is selected again within each study. Matched refers to the six H118 trained readers with the identical final adaptation step.

| Panel | Gap 14 time | Rank | Best | Best method | Matched | Gap 4 time | Best at 4 |
|---|---:|---:|---:|---|---:|---:|---:|
| Thermal | 1.000740 | 61 | .989201 | Frozen H53 | 1.000520 | .868695 | .858486 |
| Scatter | .864199 | 64 | .848095 | Current_NoPair117 | .858637 | .367924 | .366820 |
| Elastic | .057868 | 14 | .056479 | Kernel_Long | .057863 | .013199 | .012481 |
| Arena | .920446 | 43 | .854763 | Kriging | .917216 | .211233 | .209492 |
| Drop | 1.015141 | 37 | 1.000000 | Zero | 1.008330 | .929136 | .913744 |
| Vortex | .999300 | 27 | .998904 | Half_Relay145 | .999237 | .714344 | .696196 |

| Budget | Gap | Adapted | Raw | Exterior | Frozen H53 | Matched per panel | Best per panel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Time | 14 | .809616 | .844838 | .807048 | .837629 | .806967 | .791240 |
| Fixed | 14 | .808717 | .827355 | .807048 | .837629 | .807413 | .791442 |
| Time | 4 | .517422 | .533405 | .517947 | .533131 | .516678 | .509537 |
| Fixed | 4 | .517226 | .528015 | .517947 | .533131 | .516871 | .509722 |

The adaptation recovers much of the difference between the raw reader and the spatial estimate. At long range Exterior alone still does better. At short range the gain over Exterior is smaller than the gap to the strongest method in each panel. The signed reader has no far first place in this check.

## Where does the error arise?

Keep the same spatial estimate and the same learned direction. For diagnosis only, project the true signed change onto the line from the anchor to that reader, restricted to coefficients in [0, 1.25]. This gives the best possible nonnegative decision within that interval at the individual query, which uses hidden truth. Separately, project the change onto all real multiples of the spatial estimate. Neither oracle is available to a deployed algorithm.

| Far time | Active | Harmful among all | Anchor minus deployed | Line oracle | Anchor amplitude oracle | Mean relative movement |
|---|---:|---:|---:|---:|---:|---:|
| Thermal | 43.47% | 20.62% | −.000001 | .973304 | .849981 | .010800 |
| Scatter | 45.69% | 24.86% | −.004017 | .828627 | .494631 | .017866 |
| Elastic | 6.83% | 3.59% | +.000064 | .046757 | .030517 | .000393 |
| Arena | 28.07% | 15.26% | −.003876 | .862350 | .571336 | .016272 |
| Drop | 32.03% | 15.55% | −.007494 | .995088 | .895627 | .013354 |
| Vortex | 30.78% | 16.41% | −.000083 | .982059 | .797447 | .004630 |

Three different mechanisms are visible. In Thermal the initial spatial estimate is already worse than H53. In Scatter the decision worsens even that initial estimate despite nontrivial available improvement along the ray. In Arena no admissible selection on the existing ray can reach the observed Kriging mean, even with access to every answer. The bound for Arena applies to this anchor, direction and coefficient interval only. It provides a direct test for when a different representation or reference would be required. In Thermal the large gap between oracle and actual scalar prediction does not guarantee the scale is recoverable from observations.

The corruption comparisons to the older kernel cache had maximum absolute discrepancy $2.96\times10^{-7}$ in native units, including differences in numerical batching. Each passed the stated absolute and relative tolerance. For a timing example, on the same 2,030 historical and current windows in Thermal the median of eight per-slot mean forward times was 63.36 ms for Relay145, 81.61 ms for Current117, 47.77 ms for Fourier118, 40.34 ms for Graph118, 23.05 ms for Branch118, 48.80 ms for Perceiver118, 34.18 ms for Recurrent118 and 48.55 ms for Ridge118. These forward-only timings exclude shared features and the selection rule. Each per-slot estimate uses six repeats with one warmup. The time budget for training is matched separately. Equal inference latency has not been established.

[Summary manifest](probes151/manifest.json) · Archive SHA-256 `f13b89e001b30e23c3d132506eace29aa5e6a3c7751caaf350b898845601ac0e`.
