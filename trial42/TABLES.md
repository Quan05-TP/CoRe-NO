# H42 prospective results for OrderDense.Combined

[Decision](DECISION.md) · [Scoring](REPRODUCE.md) · [Verified return](return.json) · [Tables](report/) · [Reproduction](../frontier36/tables.py)

**Primary transfer criterion failed.** The required rows are combustion, cylinder, controlled_cylinder, fsi, foil, transfer, velocity. Every one must beat matched and practical at both training budgets, with eight positive seed gains and a positive lower bound. Current adds new models and ablations. All includes even perturbed inputs.

Each query uses 75 exterior reports through frame 4. Error is the spatial RMS of the center 4 by 4 increment from frame 5 to 6, averaged over queries and seeds. Skill measures percent error reduction against Hold. Gains measure percent error reduction against the named comparator. Positive favors the row's primary. Compounds use the registered weighted mean of panel risks normalized by Hold. Each pool reselects the best comparator by panel, fitted seed and paired draw. Bracketed ranges give pointwise 95% intervals from 10,000 paired draws. Descriptive panels have no such intervals. NA denotes unavailable values. Very small values may round to signed zero.

Matched contains 34 readers with the same decision rule. Practical contains 793 controls including Hold. Current has 1162. Versions often share weights. The two clocks use checkpoints of the same training path. Comparisons with different prediction runtimes do not establish equal total computation.

Transfer gives flame intensity, both cylinders together, FSI and foil equal weight. Velocity omits flame intensity and renormalizes. These are five apparatus settings. The FSI triplicates share four clusters. The 384 trained models are reused from H41. Only prediction time is additional here. No flame temperature or pressure is measured.

|Pool|Stable primary rows|Stable replicated panels|Stable replicated panel names|
|---|---|---|---|
|hold|4/7|3/5|cylinder, controlled_cylinder, foil|
|trace|7/7|5/5|combustion, cylinder, controlled_cylinder, fsi, foil|
|neural|5/7|4/5|cylinder, controlled_cylinder, fsi, foil|
|matched|0/7|0/5|None|
|practical|0/7|0/5|None|
|current|0/7|0/5|None|
|all|0/7|0/5|None|

The neural row compares the full primary with Free.Combined, which omits the neural input. The first count includes the required summaries. Neither count is a count of independent PDEs.

## 300 training seconds

|Panel|Skill|vs Trace|vs AKR|vs no network|vs matched|vs practical|vs current|
|---|---|---|---|---|---|---|---|
|combustion|-92.97|33.57 [24.53, 41.36]|-92.29 [-112.66, -73.25]|-30.64 [-43.00, -21.37]|-44.47 [-60.49, -32.85]|-93.49 [-114.10, -74.43]|-93.49 [-114.10, -74.43]|
|cylinder|6.39|15.20 [12.55, 17.42]|6.53 [4.50, 8.10]|8.21 [6.26, 10.23]|-0.57 [-1.74, 0.08]|-0.94 [-2.13, -0.36]|-1.15 [-2.28, -0.56]|
|controlled_cylinder|8.97|19.38 [18.36, 20.38]|9.05 [6.44, 10.82]|12.87 [10.39, 15.11]|-0.28 [-1.02, 0.11]|-0.65 [-1.42, -0.13]|-1.25 [-2.01, -0.74]|
|fsi|0.35|15.40 [12.58, 17.76]|1.16 [-1.11, 2.52]|14.87 [12.34, 16.71]|-0.22 [-1.84, 0.47]|-0.74 [-2.06, -0.13]|-0.98 [-2.07, -0.63]|
|foil|21.21|35.91 [32.59, 38.74]|21.29 [18.19, 23.67]|13.84 [11.61, 15.86]|-1.13 [-2.78, -0.22]|-2.09 [-3.58, -0.97]|-2.85 [-4.10, -1.86]|
|transfer|-15.93|27.87 [23.69, 31.67]|-15.53 [-20.75, -10.74]|-0.93 [-4.79, 2.14]|-15.12 [-20.09, -11.48]|-26.21 [-31.88, -21.15]|-26.62 [-32.32, -21.54]|
|velocity|9.75|23.16 [21.56, 24.57]|10.06 [8.68, 11.07]|13.14 [11.87, 14.20]|-0.56 [-1.39, -0.24]|-1.15 [-1.89, -0.80]|-1.59 [-2.20, -1.31]|

AKR is FullAKR.Native. Each following leader is a point minimizer. Ties can occur, including equivalence to Hold. The seed count and range after cluster omission here use the practical pool. Counts of physical groups describe the inventory and need not represent independent trials.

|Panel|Queries|Groups|Matched leader|Practical leader|Leader skill|Wins of 8|Omit one|
|---|---|---|---|---|---|---|---|
|combustion|5400|30|Cross.Combined|Ridge.Solo|0.27|0|-97.50 to -89.18|
|cylinder|3600|20|ConeFree.Combined|ConeFree.Nominal|7.27|0|-1.08 to -0.72|
|controlled_cylinder|3600|20|Ports.Combined|Cone.Full|9.57|0|-0.77 to -0.48|
|fsi|2160|4|March.Combined|PastWideDirect.Hard|1.08|0|-1.20 to -0.37|
|foil|3600|20|ConePure.Combined|ConePure.Nominal|22.82|0|-2.36 to -1.59|

|Summary|Pool|Single best|vs single best|vs panel leaders|Wins of 8 vs panels|Omit one vs panels|
|---|---|---|---|---|---|---|
|transfer|matched|March.Combined|-12.95 [-17.34, -9.53]|-15.12 [-20.09, -11.48]|0|-15.77 to -14.24|
|transfer|practical|NoStatic.Hard|-22.37 [-27.83, -17.49]|-26.21 [-31.88, -21.15]|0|-27.30 to -25.02|
|transfer|current|NoStatic.Hard|-22.37 [-27.83, -17.49]|-26.62 [-32.32, -21.54]|0|-27.70 to -25.42|
|velocity|matched|ConeDirect.Combined|-0.11 [-0.69, 0.29]|-0.56 [-1.39, -0.24]|0|-0.74 to -0.44|
|velocity|practical|ConeFree.Nominal|-0.88 [-1.49, -0.51]|-1.15 [-1.89, -0.80]|0|-1.32 to -1.01|
|velocity|current|RelayXFast.Nominal|-1.32 [-1.87, -0.85]|-1.59 [-2.20, -1.31]|0|-1.68 to -1.51|

### Where the improvement enters

All columns in the next table except the last two give skill against Hold. Native is the direct field. Full adds the common local action. The no-network control receives the same final rule as the primary. The next to last comparison uses the strongest reference native reader per panel. The last column gives the gain of the primary over Full. These ratios are not additive.

|Panel|Native|Full|No network|Primary|Native vs best direct|Primary vs Full|
|---|---|---|---|---|---|---|
|combustion|-68.66|-34.98|-47.71|-92.97|-56.25 [-73.34, -42.22]|-42.96 [-53.55, -32.77]|
|cylinder|6.39|6.77|-1.97|6.39|-0.57 [-1.74, 0.08]|-0.40 [-1.07, -0.01]|
|controlled_cylinder|8.97|9.21|-4.48|8.97|-0.28 [-1.02, 0.11]|-0.26 [-0.64, 0.14]|
|fsi|0.35|0.71|-17.05|0.35|-0.22 [-1.84, 0.47]|-0.36 [-0.68, -0.10]|
|foil|21.21|21.69|8.55|21.21|-1.13 [-2.78, -0.22]|-0.62 [-1.22, 0.03]|
|transfer|-9.86|-1.15|-14.86|-15.93|-16.49 [-21.62, -12.54]|-14.62 [-18.35, -11.08]|
|velocity|9.75|10.13|-3.91|9.75|-0.56 [-1.39, -0.24]|-0.43 [-0.67, -0.18]|

### Instrument, direct estimate and policy

Each column shows skill against Hold. ExactFront uses the fitted response and falls back to zero. Sharp uses the narrow response, Pedestal the fixed broad component and Combined the freely fitted broad component. These three fall back to the proposed native field. Caution and Select are separate decisions applied to the combined estimate.

|Panel|Free.ExactFront|OrderDense.Sharp|OrderDense.Pedestal|OrderDense.Combined|OrderDense.Caution|OrderDense.Select|Cone.Combined|
|---|---|---|---|---|---|---|---|
|combustion|-25.76|-83.70|-74.86|-92.97|-52.30|-58.80|-78.95|
|cylinder|0.00|6.39|6.39|6.39|5.82|5.40|6.70|
|controlled_cylinder|0.00|8.97|8.97|8.97|8.17|7.63|9.18|
|fsi|0.00|0.35|0.35|0.35|1.01|0.55|-0.96|
|foil|0.00|21.21|21.21|21.21|20.30|20.65|21.86|
|transfer|-6.44|-13.62|-11.41|-15.93|-6.00|-7.77|-12.53|
|velocity|0.00|9.75|9.75|9.75|9.44|9.24|9.61|

### Recovery decisions

Win is a strict improvement on Hold. Act is the fraction of nonzero forecasts. Prob is the predicted chance of a win. Skill uses the ratio of pooled means. Top half uses the registered selection separately per seed. Brier, ECE and AUC average within-seed scores, weighted by row count. A nonempty seed with undefined AUC makes that average unavailable.

|Panel|Subset|Act %|Prob %|Win %|Brier|ECE|AUC|Skill|Top half skill|
|---|---|---|---|---|---|---|---|---|---|
|combustion|all|64.6|54.7|15.4|0.296|0.392|0.600|-92.97|-86.09|
|combustion|active|100.0|60.9|23.9|0.354|0.371|0.401|-93.91|-105.89|
|cylinder|all|100.0|53.2|56.3|0.252|0.064|0.512|6.39|8.94|
|cylinder|active|100.0|53.2|56.3|0.252|0.064|0.512|6.39|8.94|
|controlled_cylinder|all|100.0|53.8|59.0|0.245|0.058|0.551|8.97|13.04|
|controlled_cylinder|active|100.0|53.8|59.0|0.245|0.058|0.551|8.97|13.04|
|fsi|all|100.0|49.6|49.6|0.252|0.042|0.515|0.35|0.78|
|fsi|active|100.0|49.6|49.6|0.252|0.042|0.515|0.35|0.78|
|foil|all|100.0|56.2|58.7|0.231|0.033|0.616|21.21|26.23|
|foil|active|100.0|56.2|58.7|0.231|0.033|0.616|21.21|26.23|

## 32,768 updates

|Panel|Skill|vs Trace|vs AKR|vs no network|vs matched|vs practical|vs current|
|---|---|---|---|---|---|---|---|
|combustion|-79.79|38.11 [28.89, 45.70]|-79.16 [-98.97, -61.35]|-21.72 [-33.79, -13.54]|-34.54 [-49.77, -24.83]|-80.28 [-100.89, -62.67]|-80.28 [-100.89, -62.67]|
|cylinder|7.36|16.08 [13.60, 18.06]|7.50 [5.75, 8.81]|9.16 [7.58, 10.92]|-0.21 [-0.81, 0.23]|-0.30 [-0.91, 0.03]|-0.34 [-0.98, -0.08]|
|controlled_cylinder|9.79|20.11 [19.03, 21.15]|9.87 [7.22, 11.67]|13.66 [11.16, 15.90]|0.00 [-0.69, 0.45]|-0.17 [-0.97, 0.30]|-0.60 [-1.40, -0.29]|
|fsi|0.99|15.94 [13.24, 18.22]|1.79 [-0.30, 3.06]|15.41 [12.90, 17.16]|0.41 [-1.04, 1.03]|-0.12 [-1.28, 0.33]|-0.43 [-1.33, -0.19]|
|foil|22.20|36.73 [33.40, 39.53]|22.29 [19.12, 24.62]|14.93 [12.71, 16.85]|-1.05 [-2.26, -0.03]|-1.53 [-2.79, -0.48]|-1.94 [-3.05, -1.18]|
|transfer|-12.01|30.31 [25.96, 34.16]|-11.62 [-16.68, -7.11]|2.48 [-1.34, 5.27]|-11.63 [-16.42, -8.44]|-22.26 [-27.88, -17.51]|-22.53 [-28.22, -17.82]|
|velocity|10.59|23.88 [22.29, 25.25]|10.90 [9.53, 11.88]|13.95 [12.69, 14.96]|-0.19 [-0.83, 0.16]|-0.56 [-1.18, -0.26]|-0.87 [-1.41, -0.73]|

AKR is FullAKR.Native. Each following leader is a point minimizer. Ties can occur, including equivalence to Hold. The seed count and range after cluster omission here use the practical pool. Counts of physical groups describe the inventory and need not represent independent trials.

|Panel|Queries|Groups|Matched leader|Practical leader|Leader skill|Wins of 8|Omit one|
|---|---|---|---|---|---|---|---|
|combustion|5400|30|Cross.Combined|Ridge.Solo|0.27|0|-83.61 to -76.80|
|cylinder|3600|20|ConeFree.Combined|ConeFree.Full|7.64|0|-0.37 to -0.24|
|controlled_cylinder|3600|20|ConeFree.Combined|ConeFree.Full|9.94|2|-0.25 to 0.04|
|fsi|2160|4|March.Combined|ConeFree.Hard|1.10|2|-0.51 to 0.11|
|foil|3600|20|ConePure.Combined|ConePure.Nominal|23.37|0|-1.72 to -1.21|

|Summary|Pool|Single best|vs single best|vs panel leaders|Wins of 8 vs panels|Omit one vs panels|
|---|---|---|---|---|---|---|
|transfer|matched|March.Combined|-9.04 [-13.26, -6.01]|-11.63 [-16.42, -8.44]|0|-12.15 to -10.78|
|transfer|practical|Recurrent.Supported|-18.49 [-23.90, -13.79]|-22.26 [-27.88, -17.51]|0|-23.16 to -21.31|
|transfer|current|Recurrent.Supported|-18.49 [-23.90, -13.81]|-22.53 [-28.22, -17.82]|0|-23.44 to -21.58|
|velocity|matched|ConeFree.Combined|0.10 [-0.30, 0.45]|-0.19 [-0.83, 0.16]|0|-0.33 to -0.10|
|velocity|practical|ConeFree.Nominal|-0.35 [-0.80, 0.00]|-0.56 [-1.18, -0.26]|0|-0.71 to -0.47|
|velocity|current|RelayXFast.Nominal|-0.57 [-1.01, -0.35]|-0.87 [-1.41, -0.73]|0|-0.95 to -0.82|

### Where the improvement enters

All columns in the next table except the last two give skill against Hold. Native is the direct field. Full adds the common local action. The no-network control receives the same final rule as the primary. The next to last comparison uses the strongest reference native reader per panel. The last column gives the gain of the primary over Full. These ratios are not additive.

|Panel|Native|Full|No network|Primary|Native vs best direct|Primary vs Full|
|---|---|---|---|---|---|---|
|combustion|-55.31|-30.04|-47.71|-79.79|-43.79 [-60.43, -31.47]|-38.26 [-50.04, -27.50]|
|cylinder|7.36|7.31|-1.97|7.36|-0.21 [-0.81, 0.23]|0.05 [-0.15, 0.28]|
|controlled_cylinder|9.79|9.67|-4.48|9.79|0.00 [-0.69, 0.45]|0.13 [-0.19, 0.47]|
|fsi|0.99|0.93|-17.05|0.99|0.41 [-1.04, 1.03]|0.06 [-0.17, 0.25]|
|foil|22.20|22.34|8.55|22.20|-1.05 [-2.26, -0.03]|-0.18 [-0.72, 0.40]|
|transfer|-5.89|0.43|-14.86|-12.01|-12.72 [-17.67, -9.18]|-12.49 [-16.41, -8.90]|
|velocity|10.59|10.59|-3.91|10.59|-0.19 [-0.83, 0.16]|0.00 [-0.19, 0.20]|

### Instrument, direct estimate and policy

Each column shows skill against Hold. ExactFront uses the fitted response and falls back to zero. Sharp uses the narrow response, Pedestal the fixed broad component and Combined the freely fitted broad component. These three fall back to the proposed native field. Caution and Select are separate decisions applied to the combined estimate.

|Panel|Free.ExactFront|OrderDense.Sharp|OrderDense.Pedestal|OrderDense.Combined|OrderDense.Caution|OrderDense.Select|Cone.Combined|
|---|---|---|---|---|---|---|---|
|combustion|-25.76|-70.33|-61.63|-79.79|-47.62|-50.19|-70.55|
|cylinder|0.00|7.36|7.36|7.36|6.56|6.49|7.22|
|controlled_cylinder|0.00|9.79|9.79|9.79|8.75|8.53|9.73|
|fsi|0.00|0.99|0.99|0.99|1.16|0.77|-0.25|
|foil|0.00|22.20|22.20|22.20|21.14|21.71|22.72|
|transfer|-6.44|-9.64|-7.47|-12.01|-4.42|-5.05|-9.90|
|velocity|0.00|10.59|10.59|10.59|9.98|10.00|10.31|

### Recovery decisions

Win is a strict improvement on Hold. Act is the fraction of nonzero forecasts. Prob is the predicted chance of a win. Skill uses the ratio of pooled means. Top half uses the registered selection separately per seed. Brier, ECE and AUC average within-seed scores, weighted by row count. A nonempty seed with undefined AUC makes that average unavailable.

|Panel|Subset|Act %|Prob %|Win %|Brier|ECE|AUC|Skill|Top half skill|
|---|---|---|---|---|---|---|---|---|---|
|combustion|all|64.6|55.0|16.2|0.297|0.388|0.605|-79.79|-75.01|
|combustion|active|100.0|61.7|25.0|0.358|0.368|0.403|-80.60|-88.65|
|cylinder|all|100.0|54.4|58.0|0.250|0.068|0.518|7.36|10.41|
|cylinder|active|100.0|54.4|58.0|0.250|0.068|0.518|7.36|10.41|
|controlled_cylinder|all|100.0|54.7|61.2|0.242|0.071|0.553|9.79|14.20|
|controlled_cylinder|active|100.0|54.7|61.2|0.242|0.071|0.553|9.79|14.20|
|fsi|all|100.0|50.2|51.6|0.253|0.049|0.508|0.99|1.71|
|fsi|active|100.0|50.2|51.6|0.253|0.049|0.508|0.99|1.71|
|foil|all|100.0|57.1|60.1|0.228|0.037|0.621|22.20|27.30|
|foil|active|100.0|57.1|60.1|0.228|0.037|0.621|22.20|27.30|

## Mechanism checks at 300 training seconds

The full [paired](report/paired.csv), [contrast](report/contrasts.csv), [scale](report/projection.csv), [depth](report/depth.csv) and [stratified](report/strata_pool.csv) tables preserve both budgets.

Each cell gives the gain of OrderDense.Native over a frozen variant. A response to a perturbation alone cannot identify a physical mechanism.

|Panel|OrderDense.Rewind|OrderDense.ReverseDepth|OrderDense.NoCoarse|OrderDense.OrderNoCycle|OrderDense.OrderNoPhase|OrderDense.OrderStatic|
|---|---|---|---|---|---|---|
|combustion|-54.98 [-70.45, -42.29]|0.07 [-0.34, 0.43]|-23.18 [-27.32, -18.59]|-45.50 [-58.15, -34.63]|-14.71 [-25.50, -6.31]|-56.44 [-73.25, -42.97]|
|cylinder|3.24 [1.49, 4.64]|3.24 [2.47, 3.81]|2.56 [1.11, 3.79]|-0.86 [-1.85, -0.02]|2.91 [1.70, 3.96]|3.14 [0.99, 5.15]|
|controlled_cylinder|5.50 [3.52, 6.89]|4.65 [3.09, 5.96]|3.76 [2.37, 4.82]|-0.35 [-0.92, 0.20]|3.16 [2.20, 3.99]|7.04 [5.61, 8.22]|
|fsi|-0.17 [-1.29, 0.58]|0.33 [-0.04, 0.60]|-0.20 [-1.26, 0.46]|0.14 [-0.44, 0.63]|-0.06 [-0.79, 0.58]|4.75 [2.56, 6.51]|
|foil|18.29 [15.13, 20.71]|10.33 [8.63, 12.29]|10.94 [8.83, 12.68]|1.53 [0.55, 2.48]|6.78 [5.14, 8.51]|17.72 [14.77, 20.08]|
|transfer|-9.51 [-14.00, -5.90]|2.94 [2.49, 3.40]|-4.58 [-6.26, -2.97]|-13.40 [-17.51, -10.02]|-3.07 [-6.87, -0.07]|-8.37 [-12.98, -4.63]|
|velocity|7.41 [6.19, 8.34]|4.65 [4.00, 5.31]|4.41 [3.58, 5.08]|0.30 [-0.12, 0.69]|3.06 [2.41, 3.72]|9.04 [7.72, 10.11]|

Native depth diagnostics use all four temporal increments for OrderDense. Temporal scores compare component RMS to zero. Phase scores concern the first harmonic and are unavailable without support. They are distinct from the final increment and from the decision rule.

|Panel|Depth|Skill|DC|First|Nyquist|Coherence|Absolute|Relative|Quadrature|
|---|---|---|---|---|---|---|---|---|---|
|combustion|1|-13.952|-83.740|-67.100|-99.869|0.266|0.521|0.994|NA|
|combustion|5|-23.053|-57.336|-89.027|-130.223|0.168|0.274|0.395|0.020|
|cylinder|1|32.160|43.473|23.415|16.274|0.646|0.525|1.000|NA|
|cylinder|5|6.633|12.624|-1.968|-4.639|0.149|0.099|0.113|0.037|
|controlled_cylinder|1|31.959|45.503|22.314|12.676|0.633|0.520|1.000|NA|
|controlled_cylinder|5|9.555|16.356|3.363|3.854|0.277|0.148|0.218|0.406|
|fsi|1|16.213|25.554|2.713|3.543|0.278|0.206|1.000|NA|
|fsi|5|0.255|2.739|-1.718|-0.772|0.025|0.016|0.010|-0.008|
|foil|1|41.491|54.763|45.463|30.513|0.839|0.698|1.000|NA|
|foil|5|24.096|35.020|26.554|19.037|0.681|0.465|0.676|0.741|

Each of four orthogonal field components is assessed on its own. Signed limit fits one scalar with knowledge of each true target. It is a retrospective direction diagnostic, unavailable at inference. Cosines exclude zero support. A high value of the limit for the one-dimensional mean is automatic on nonzero predictions.

|Panel|Component|Native skill|Native cosine|Native signed limit|Full skill|Final skill|Final active %|
|---|---|---|---|---|---|---|---|
|combustion|mean|-52.776|0.067|98.927|-23.83|-67.02|64.6|
|combustion|row|-99.922|0.031|34.022|-55.73|-165.68|64.6|
|combustion|column|-85.567|0.012|35.372|-47.74|-94.71|64.6|
|combustion|interaction|-52.100|0.005|11.097|-25.37|-70.05|64.6|
|cylinder|mean|12.502|0.257|100.000|12.65|12.50|100.0|
|cylinder|row|-1.911|0.057|34.404|-1.05|-1.91|100.0|
|cylinder|column|3.343|0.119|42.712|3.50|3.34|100.0|
|cylinder|interaction|-1.258|0.029|13.415|-0.78|-1.26|100.0|
|controlled_cylinder|mean|18.295|0.295|100.000|18.23|18.29|100.0|
|controlled_cylinder|row|-1.537|0.062|36.648|-1.13|-1.54|100.0|
|controlled_cylinder|column|4.092|0.126|42.312|4.36|4.09|100.0|
|controlled_cylinder|interaction|-0.347|0.040|15.018|-0.08|-0.35|100.0|
|fsi|mean|3.215|0.130|100.000|3.58|3.21|100.0|
|fsi|row|-1.978|0.020|31.130|-1.50|-1.98|100.0|
|fsi|column|-0.950|0.032|33.326|-0.68|-0.95|100.0|
|fsi|interaction|-0.476|0.008|10.606|-0.39|-0.48|100.0|
|foil|mean|30.733|0.268|100.000|31.37|30.73|100.0|
|foil|row|-1.160|0.084|38.277|-0.02|-1.16|100.0|
|foil|column|13.174|0.168|51.107|13.00|13.17|100.0|
|foil|interaction|-0.015|0.052|15.876|0.04|-0.02|100.0|

### Retrained controls and nominal conditions

|Panel|OrderNoCycle.Native|OrderNoPhase.Native|OrderNoLift.Native|OrderHybrid.Native|AxisMulti.Native|Cone.Native|
|---|---|---|---|---|---|---|
|combustion|4.40 [-4.12, 11.58]|-0.47 [-9.71, 7.82]|-0.21 [-7.70, 6.65]|-9.56 [-18.18, -3.05]|6.46 [-2.23, 15.60]|-7.85 [-17.09, -0.31]|
|cylinder|-0.38 [-1.44, 0.38]|-0.24 [-1.30, 0.62]|0.15 [-1.08, 1.05]|1.05 [-0.16, 1.88]|-0.11 [-0.96, 0.54]|-0.33 [-1.45, 0.60]|
|controlled_cylinder|-0.61 [-1.21, 0.13]|-0.69 [-1.29, -0.19]|-0.60 [-1.32, 0.14]|1.63 [0.99, 2.22]|-0.31 [-0.91, 0.20]|-0.22 [-0.84, 0.41]|
|fsi|-0.39 [-0.92, 0.09]|-0.52 [-0.95, -0.01]|0.22 [-0.76, 1.05]|1.30 [0.75, 1.80]|-0.57 [-1.02, -0.11]|1.29 [0.33, 2.05]|
|foil|0.10 [-1.17, 1.23]|-1.11 [-2.30, 0.01]|-0.56 [-1.54, 0.46]|2.00 [0.80, 3.03]|0.54 [-0.65, 1.72]|-0.84 [-2.17, 0.38]|
|transfer|1.57 [-1.70, 4.57]|-0.59 [-4.06, 2.72]|-0.18 [-2.97, 2.62]|-2.46 [-5.53, -0.13]|2.51 [-0.92, 6.66]|-2.78 [-6.08, -0.01]|
|velocity|-0.28 [-0.74, 0.13]|-0.67 [-1.07, -0.31]|-0.16 [-0.67, 0.31]|1.52 [1.09, 1.92]|-0.12 [-0.52, 0.25]|0.15 [-0.41, 0.64]|

These are gains of the native estimator over retrained alternatives. Training a different width or loss changes the interpretation of an ablation. The following subgroups are descriptive. Positive seeds are counted against the lowest risk practical control by seed.

|Panel|Condition|Windows|Primary skill|Practical leader|Leader skill|Gain|Positive seeds|
|---|---|---|---|---|---|---|---|
|combustion|width20|1800|-75.19|Fourier.Supported|4.13|-82.74|0|
|combustion|gap1|1800|-41.90|Fourier.WideKL|3.26|-46.68|0|
|combustion|width20_gap1|600|-39.13|Free.ChangeFirst|7.47|-50.36|0|
|combustion|width40|1800|-138.61|Recurrent.WideKL|5.05|-151.29|0|
|combustion|width40_gap1|600|-38.45|Fourier.Supported|9.07|-52.27|0|
|combustion|width60|1800|-77.60|Ridge.Solo|0.02|-77.63|0|
|combustion|width60_gap1|600|-45.07|Free.Solo|2.38|-48.61|0|
|combustion|gap2|1800|-93.98|Free.Solo|2.77|-99.50|0|
|combustion|width20_gap2|600|-56.04|Free.Grid|12.25|-77.83|0|
|combustion|width40_gap2|600|-159.30|Attention.Solo|8.77|-184.24|0|
|combustion|width60_gap2|600|-76.88|Free.Solo|0.76|-78.24|0|
|combustion|gap4|1800|-127.30|Ridge.Solo|0.22|-127.80|0|
|combustion|width20_gap4|600|-127.92|Conv.WideKL|4.32|-138.20|0|
|combustion|width40_gap4|600|-194.84|Ridge.Solo|0.34|-195.86|0|
|combustion|width60_gap4|600|-97.98|Ridge.Solo|0.19|-98.36|0|
|cylinder|width20|1200|13.62|PastWideDirect.Full|18.65|-6.18|0|
|cylinder|gap1|1200|4.66|Cone.Identified|4.65|0.02|3|
|cylinder|width20_gap1|400|10.42|SymWide.Identified|14.64|-4.94|0|
|cylinder|out|1800|7.24|Drift|8.32|-1.18|0|
|cylinder|width40|1200|4.96|ConeDirect.Caution|6.35|-1.48|0|
|cylinder|width40_gap1|400|2.27|ConeFree.Identified|2.35|-0.08|2|
|cylinder|width60|1200|3.29|Free.SteadyGrid|3.64|-0.37|1|
|cylinder|width60_gap1|400|2.67|WindowFree.Native|2.44|0.23|3|
|cylinder|gap2|1200|6.42|Drift|6.46|-0.04|3|
|cylinder|width20_gap2|400|15.07|SymWide.Nominal|19.38|-5.34|0|
|cylinder|width40_gap2|400|5.00|Window.Identified|4.69|0.33|4|
|cylinder|width60_gap2|400|2.56|Free.SteadyGrid|4.43|-1.96|0|
|cylinder|gap4|1200|6.90|ConeFree.Nominal|8.91|-2.20|0|
|cylinder|width20_gap4|400|13.87|Cross.Margin|21.61|-9.87|0|
|cylinder|width40_gap4|400|5.72|ConeDirect.Model|9.44|-4.11|0|
|cylinder|width60_gap4|400|3.88|WindowFree.Contrast|4.42|-0.56|2|
|cylinder|in|1800|4.97|ConeFree.Identified|6.26|-1.38|0|
|controlled_cylinder|width20|1200|18.82|Ports.Margin|20.89|-2.62|0|
|controlled_cylinder|gap1|1200|5.43|WindowFree.Identified|6.69|-1.34|0|
|controlled_cylinder|width20_gap1|400|13.34|Ports.Verify|14.73|-1.64|1|
|controlled_cylinder|out|1800|8.44|PastWideDirect.Full|9.45|-1.12|0|
|controlled_cylinder|width40|1200|6.67|Cone.Full|8.38|-1.87|0|
|controlled_cylinder|width40_gap1|400|1.25|NoStatic.Contrast|5.28|-4.26|0|
|controlled_cylinder|width60|1200|4.84|ConeFree.Contrast|4.46|0.39|3|
|controlled_cylinder|width60_gap1|400|3.59|ConeNoJet.Contrast|3.40|0.20|3|
|controlled_cylinder|gap2|1200|7.75|Cone.Full|8.82|-1.17|0|
|controlled_cylinder|width20_gap2|400|17.02|Aperture.Model|21.00|-5.04|0|
|controlled_cylinder|width40_gap2|400|5.00|Cone.Full|7.39|-2.58|0|
|controlled_cylinder|width60_gap2|400|4.23|NoStatic.Contrast|4.17|0.06|2|
|controlled_cylinder|gap4|1200|10.60|ConePure.Full|10.90|-0.33|0|
|controlled_cylinder|width20_gap4|400|21.50|ConeDirect.Hard|24.02|-3.32|0|
|controlled_cylinder|width40_gap4|400|8.98|PastWideDirect.Contrast|10.05|-1.20|0|
|controlled_cylinder|width60_gap4|400|5.50|ConePure.Native|5.16|0.36|2|
|controlled_cylinder|in|1800|9.35|Cone.Full|9.69|-0.38|0|
|fsi|width20|720|1.42|PastWideDirect.Model|2.82|-1.45|0|
|fsi|gap1|720|-0.56|Inward.Identified|0.62|-1.19|0|
|fsi|width20_gap1|240|-0.30|Inward.Identified|2.22|-2.58|0|
|fsi|width40|720|-0.45|Ridge.Identified|1.16|-1.63|0|
|fsi|width40_gap1|240|-1.51|NoStatic.Contrast|0.73|-2.26|0|
|fsi|width60|720|0.14|TraceJ0|0.32|-0.18|2|
|fsi|width60_gap1|240|0.10|NoStatic.Caution|0.07|0.03|4|
|fsi|gap2|720|-0.22|PastWideDirect.Hard|0.68|-0.90|0|
|fsi|width20_gap2|240|0.34|Inward.Solo|1.85|-1.54|0|
|fsi|width40_gap2|240|-1.26|PastWideDirect.Margin|0.67|-1.94|0|
|fsi|width60_gap2|240|0.20|TraceJ0|0.37|-0.17|3|
|fsi|gap4|720|0.99|Ports.Model|1.80|-0.82|0|
|fsi|width20_gap4|240|2.68|Ports.Model|4.34|-1.73|0|
|fsi|width40_gap4|240|0.39|Ridge.Identified|2.02|-1.67|0|
|fsi|width60_gap4|240|0.12|WindowFree.Identified|0.38|-0.26|2|
|foil|width20|1200|23.07|ConePure.Nominal|25.13|-2.74|1|
|foil|gap1|1200|15.41|ConePure.Full|16.18|-0.91|1|
|foil|width20_gap1|400|20.77|DynamicCouple.Nominal|23.52|-3.59|0|
|foil|in|1800|21.88|ConePure.Full|22.98|-1.43|0|
|foil|width40|1200|23.17|Cone.Full|25.25|-2.79|0|
|foil|width40_gap1|400|15.24|Cone.Contrast|17.46|-2.69|0|
|foil|width60|1200|17.17|ConePure.Contrast|18.32|-1.41|0|
|foil|width60_gap1|400|9.49|ConePure.Contrast|9.29|0.22|1|
|foil|gap2|1200|21.74|ConePure.Nominal|22.90|-1.50|0|
|foil|width20_gap2|400|28.45|ConeNoJet.Nominal|30.20|-2.50|0|
|foil|width40_gap2|400|23.30|ConePure.Nominal|25.26|-2.62|0|
|foil|width60_gap2|400|13.01|ConeFree.Contrast|14.41|-1.64|0|
|foil|gap4|1200|22.69|ConePure.Nominal|24.92|-2.97|0|
|foil|width20_gap4|400|20.80|ConePure.Hard|23.40|-3.39|1|
|foil|width40_gap4|400|25.51|Cone.Nominal|27.90|-3.32|0|
|foil|width60_gap4|400|21.66|ConePure.Nominal|24.08|-3.18|0|
|foil|out|1800|20.58|ConePure.Nominal|22.71|-2.76|0|

## Resource account

The 384 shared paths used 32.661 summed fit hours and 32.671 summed hours under the recorded total path timers. The eight prediction jobs used 1.741 summed hours. These figures are not wall time. Each path enters once. Consult [training](report/training.csv), [stages](report/stages.csv) and [inference](report/inference.csv) for the separate timings.

|Model|Parameters|Min steps at 300 s|Max steps at 300 s|Seconds at fixed steps|Peak GiB|
|---|---|---|---|---|---|
|OrderDense|4105728|64000|67072|146.52 to 153.32|4.441|
|Order|2374016|86016|89600|109.81 to 114.36|4.433|
|OrderFast|1687296|107008|110080|89.33 to 91.96|4.430|
|OrderHybrid|2521472|80384|83456|117.19 to 122.19|4.433|
|OrderFlow|2374016|85504|89088|110.19 to 114.81|4.433|
|OrderNoCycle|2374016|84480|88064|111.63 to 116.40|4.433|
|OrderAxis|2374016|87040|90112|108.87 to 113.01|4.433|
|OrderNoLift|2374016|84480|88064|111.62 to 116.02|4.433|
|OrderNoPhase|2374016|85504|89088|109.91 to 114.53|4.433|
|AxisMulti|2265472|84992|88576|110.56 to 115.41|4.432|
|AxisFast|1480192|113664|116224|84.40 to 86.53|4.429|
|AxisPlain|1743616|97792|100352|97.63 to 100.42|4.430|
|RelayXFast|2438660|50176|50688|192.13 to 195.45|4.433|
|Span|3745024|49152|51200|191.29 to 198.82|4.439|
|March|5602998|29696|30208|320.24 to 330.73|4.454|
|Transport|4393076|37376|38912|252.04 to 261.85|4.443|
|Regress|2679600|95232|99840|98.13 to 102.88|4.435|
|SymWide|5153478|59392|62464|156.86 to 164.20|4.444|
|LiftNative|5744070|43008|44544|218.29 to 228.12|4.446|
|PastWideDirect|5138406|58880|61952|157.75 to 165.64|4.444|
|Conv|2183198|43520|44032|222.55 to 225.79|4.433|
|Fourier|2249822|58880|59392|165.43 to 166.29|4.433|
|DeepONet|4989286|122368|123392|79.66 to 80.32|4.443|
|Attention|2124190|24064|24576|396.47 to 400.76|4.433|
|Chart|3683845|53248|55296|177.33 to 183.53|4.439|
|ChartDirect|3683845|49664|51200|190.41 to 196.61|4.439|
|Flight|3296162|56832|59392|165.24 to 172.15|4.438|
|Branch|2909504|54784|56832|172.94 to 179.02|4.436|
|Aperture|4785800|45568|47616|205.42 to 213.95|4.443|
|Inward|3974505|27136|27648|350.82 to 358.36|4.440|
|TravelTrim|2456608|86016|89088|110.01 to 114.07|4.435|
|TravelBig|4192928|70144|73728|133.19 to 139.46|4.441|
|Cone|4016640|60416|62976|155.22 to 161.88|4.440|
|ConeFree|4016640|60416|62976|155.10 to 161.50|4.442|
|ConePure|4016640|60416|62976|156.03 to 162.25|4.440|
|ConeDirect|4601632|53248|55296|176.75 to 183.64|4.444|
|ConeNoJet|4016640|60416|62976|155.78 to 162.29|4.442|
|Window|4058192|50176|52224|188.12 to 195.41|4.442|
|WindowFree|4058192|50176|52224|187.70 to 194.91|4.442|
|Ports|3240848|30208|31232|311.06 to 321.46|4.437|
|ControlWide|5542665|49664|51712|189.62 to 197.40|4.446|
|Anchor|3185385|55296|55808|175.46 to 177.94|4.439|
|DynamicCouple|5688774|44544|46592|210.69 to 220.37|4.446|
|NoStatic|3555785|28160|28672|337.29 to 343.83|4.439|
|Intense|2983494|75264|77824|126.09 to 130.67|4.436|
|Recurrent|1309894|93696|94720|103.49 to 104.74|4.429|
|Cross|133255|31744|32768|298.51 to 306.57|4.425|
|SymMetric|2983494|74240|77312|127.12 to 131.74|4.436|
