# Separating the value of a historical record from a change of policy

[Score contract](CONTRACT68.md) · [implementation](swap68.py)

Use the recorded six potential predictions and policy choices after unblinding. The H67 question follows inspection of its scores. This H68 question is specified before deployment. There are no new supervised fits, threshold searches or changes to either gate. Every statistic refers to the realized finite set of experiments. No individual window is released.

**Reader and choice.** With $R_{ij}$ denoting the normalized risk of reader $i$ using policy $j$, 0 is the current packet alone and 1 includes adaptation from the fixed exterior record. Compute the two changes for the reader at matched purchases, $R_{00}-R_{10}$ and $R_{01}-R_{11}$. Their average measures the reader contribution. Average $R_{00}-R_{01}$ and $R_{10}-R_{11}$ for the decision contribution. By algebra their sum is $R_{00}-R_{11}$. This symmetric decomposition can also be read as a two-player Shapley allocation. Report both paths and their difference. An information set changes too when moving from 0 to 1. A positive total cannot be assigned purely to a better model. Identical-exposure controls inside each track answer a different question.

**Context and the current pilot.** For the nominated policy, randomly permute the actions while keeping their empirical frequencies. Under a uniformly random permutation, the expected error is the sum of the corresponding frequency-weighted errors. Do this once in each system and once separately inside each trajectory and query center. All endpoints for a particular center share the same exterior record. The difference between global random and local random assesses concentration of useful actions across different contexts. Local random minus actual assesses the value of sharing the correct action with the individual pilot *within* that context. The two contributions sum to the full frequency-matched advantage. These labels describe pairing effects under this permutation. They do not imply a policy was explicitly told the time or the trajectory. Correlated endpoints do not supply independent observations.

**Why transfer fails.** On each paired history purchase let $r=y-\hat y_0$ and $d=\hat y_1-\hat y_0$ be centered. Then the norm improvement is
$$
\frac{2\langle r,d\rangle-\|d\|^2}{\|r\|+\|r-d\|}
$$
with value zero when both residuals vanish. Allocate harmful transfers to a move with nonpositive projection onto the true residual, or a move in a useful halfspace that overshoots. The best scalar along this line is $\langle r,d\rangle/\|d\|^2$ for $d\ne 0$. Compare unrestricted, restricted to [0,1], and restricted to the two endpoints. All three use the answer. None is a deployable choice. They measure the scope for sign and step calibration while keeping the proposed direction fixed. An estimate orthogonal to the useful direction requires more than changing a scalar.

Report unnormalized contributions by fifths of each precommitted score, using empirical thresholds within each panel, seed, clock and distance, with ties kept together. Empty groups are retained. The bins measure association rather than statistical coverage. No score from this supplement selects an estimator, panel or action in the main trial.
