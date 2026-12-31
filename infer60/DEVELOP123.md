# H122 and H123 · Learning the value of a fitted correction on different systems

[Exterior features](evidence122.py) · [Field construction](data122.py) · [Policy](policy123.py) · [Folds and loss](dev123.py) · [Aggregate](probes123/macro.csv) · [Per system](probes123/panels.csv) · [Full exploratory record](probes123/scores.csv)

## Design

Fit an action on a fixed 4 by 4 centered increment. A spatial forecast is a mixture of 13 component readers, their exterior proxy mixture, an extra readout and zero. In this replay the extra readout repeats the H53 forecast. The fitted state is separate. For each of the three orthogonal bands of [H114](DEVELOP114.md) predict a bounded gain on the spatial forecast and a step toward the conditional internal state. The **Attenuate** arm freezes the initial spatial mixture but learns a spatial multiplier, a state gate and a diagnostic margin. **Decision** also learns how to weight spatial proposals. **NoState** refits after removing the state from the policy. The separate test intervention NoState in the result files removes the last correction with all weights held fixed.

Use only the twelve opened development panels. Each pair of simulations that shares a generation design is held out together. These three pairs are Alfven and Plate, Cattaneo and ZK, Internal and Exchange. Scatter, Thermal and Elastic each form another outer group. Drop, Vortex and Arena form a seventh group and are never in a gradient step. Every held-out run has both distances excluded from its training set. H106 and H110 public studies supply no training data. This is exploratory transfer across old data. The outer groups are not independent of previous design choices.

One minibatch draws 192 requests, balanced by panel and distance. For panel $i$, let $s_r$ be the scale of the observed exterior change and $t_r$ the RMS of the true centered target. Draw with probability $p_r$ equal to a mixture of .14 uniform and .86 proportional to $t_r+.21s_r$. Rescale each target and prediction by $1/(p_r D_i)$, where $D_i=\sum_r t_r$. The expected norm term is exactly the panel ratio. An auxiliary bounded signed-improvement regression is trained jointly. It uses labels only on the training fold. The sum is a surrogate and the auxiliary score does not certify conditional risk. The optimizer uses four checkpoints on one path and does no held-out adaptation. All steps run on the compute nodes.

| Model and step | Far all | Far simulations | Far public | Far never trained | Near all |
|---|---:|---:|---:|---:|---:|
| Decision 32 | .73761 | .65435 | .82088 | .98400 | .36295 |
| Decision 832 | .74319 | .63738 | .84899 | 1.04086 | .36505 |
| Attenuate 384 | .72637 | .63894 | .81380 | .98094 | .36360 |
| Attenuate 832 | .72348 | .63212 | .81484 | .98425 | .36075 |
| NoState refit 832 | .85201 | .86728 | .83674 | 1.00690 | .38608 |

Eight seeds. The other six exploratory design choices have only the first seed. With Attenuate at 832, removing the fitted correction at test time changes far public error from .81484 to **.81253**. The same intervention worsens far simulated performance from .63212 to .87698. The unfiltered candidate alone has far public error 3.78439. The three public holdouts never used for fitting have error .98425 with the correction and .97919 without. Scatter scores .87574, Thermal .99685 and Elastic .06372. Making the spatial mixture more flexible worsens out-of-family transfer with longer training. This strongly limits an argument for better learned dynamics from the combined score. The [H107 caveats](DEVELOP107.md) still apply.

## Duplicate audit

[Hash-only audit](overlap122.py) · [210 comparisons](probes122/overlap.csv)

For both gaps the complete H110 view signatures of float32 history and ordered current packets match no full signature of another source checked. The comparison covers the twelve development panels, the H106 public panels, a re-extraction at H110 geometry of the H66 SIDA test archive and pairwise H110 sources. Distinct signatures do not imply distinct physical regimes, no partial overlap, or statistical independence. In particular different tick counts force different byte lengths. The audit does not invoke any reader on H110 or read any H110 answer.

Development archive SHA-256 `3cf23d6d650b0ab8c1b3d7a4b3696a62fabd2e964df466b48c6715b244cf21cb`. Duplicate audit archive `94bdaa5cbdb8dcbbf06dcd541cfcc9a87c080a225d4e9a7dc508da04108bb91d`.
