# H41 prospective results for OrderDense.Combined

[Decision](DECISION.md) · [Scoring](SCORING.md) · [Verified return](return.json) · [Tables](report/) · [Reproduction](../frontier36/tables.py)

**Primary transfer criterion failed.** The required rows are Room, Benard10000, Benard100000, Benard1000000, heat, transfer. Every one must beat matched and practical at both training budgets, with eight positive seed gains and a positive lower bound. Current adds new models and ablations. All includes even perturbed inputs.

Each query uses 75 exterior reports through frame 4. Error is the spatial RMS of the center 4 by 4 increment from frame 5 to 6, averaged over queries and seeds. Skill measures percent error reduction against Hold. Gains measure percent error reduction against the named comparator. Positive favors the row's primary. Compounds use the registered weighted mean of panel risks normalized by Hold. Each pool reselects the best comparator by panel, fitted seed and paired draw. Bracketed ranges give pointwise 95% intervals from 10,000 paired draws. Descriptive panels have no such intervals. NA denotes unavailable values. Very small values may round to signed zero.

Matched contains 34 readers with the same decision rule. Practical contains 793 controls including Hold. Current has 1162. Versions often share weights. The two clocks use checkpoints of the same training path. Comparisons with different prediction runtimes do not establish equal total computation.

Transfer gives Room half the weight. Each thermal condition has weight one sixth. All three Rayleigh numbers belong to one system. Resample the 36 rooms and the 24 thermal starts, linking the latter across control values.

|Pool|Stable primary rows|Stable replicated panels|Stable replicated panel names|
|---|---|---|---|
|hold|6/6|4/4|Room, Benard10000, Benard100000, Benard1000000|
|trace|6/6|4/4|Room, Benard10000, Benard100000, Benard1000000|
|neural|6/6|4/4|Room, Benard10000, Benard100000, Benard1000000|
|matched|4/6|2/4|Benard10000, Benard100000|
|practical|3/6|2/4|Benard10000, Benard100000|
|current|0/6|0/4|None|
|all|0/6|0/4|None|

The neural row compares the full primary with Free.Combined, which omits the neural input. The first count includes the required summaries. Neither count is a count of independent PDEs.

## 300 training seconds

|Panel|Skill|vs Trace|vs AKR|vs no network|vs matched|vs practical|vs current|
|---|---|---|---|---|---|---|---|
|Room|90.71|96.56 [95.01, 97.66]|90.75 [87.14, 93.53]|54.64 [45.56, 63.68]|-1.76 [-4.85, 0.05]|-1.76 [-4.89, -0.09]|-1.76 [-5.01, -0.71]|
|Benard10000|96.12|98.47 [98.35, 98.58]|97.55 [97.33, 97.74]|96.24 [95.94, 96.49]|25.58 [22.77, 27.71]|25.58 [22.51, 27.62]|-11.23 [-13.88, -8.87]|
|Benard100000|87.30|87.66 [86.73, 88.50]|87.47 [86.48, 88.33]|90.13 [89.38, 90.86]|12.63 [10.53, 14.70]|12.63 [10.53, 14.70]|-1.76 [-4.06, -0.00]|
|Benard1000000|31.76|35.30 [29.84, 40.13]|32.40 [26.39, 37.54]|65.19 [62.16, 68.01]|1.63 [-0.38, 2.95]|-0.13 [-3.28, 1.56]|-2.32 [-3.76, -1.51]|
|transfer|81.22|91.13 [89.86, 92.21]|82.98 [81.02, 84.68]|76.97 [75.05, 78.74]|3.28 [1.83, 4.30]|2.25 [0.12, 3.47]|-2.40 [-3.69, -1.82]|
|heat|71.73|81.61 [79.49, 83.80]|76.49 [74.26, 78.63]|80.18 [79.06, 81.34]|4.83 [3.17, 5.91]|3.51 [0.81, 5.02]|-2.61 [-3.91, -1.87]|

AKR is FullAKR.Native. Each following leader is a point minimizer. Ties can occur, including equivalence to Hold. The seed count and range after cluster omission here use the practical pool. Counts of physical groups describe the inventory and need not represent independent trials.

|Panel|Queries|Groups|Matched leader|Practical leader|Leader skill|Wins of 8|Omit one|
|---|---|---|---|---|---|---|---|
|Room|5760|36|WindowFree.Combined|WindowFree.Combined|90.87|0|-2.29 to -0.89|
|Benard10000|3240|24|Cone.Combined|Cone.Native|94.79|8|25.18 to 25.89|
|Benard100000|3240|24|ConeNoJet.Combined|ConeNoJet.Contrast|85.46|8|12.23 to 12.89|
|Benard1000000|3240|24|Cone.Combined|Cone.Hard|31.84|2|-0.58 to 0.45|

|Summary|Pool|Single best|vs single best|vs panel leaders|Wins of 8 vs panels|Omit one vs panels|
|---|---|---|---|---|---|---|
|transfer|matched|Cone.Combined|4.17 [2.85, 5.38]|3.28 [1.83, 4.30]|8|3.11 to 3.51|
|transfer|practical|Cone.Combined|4.17 [2.84, 5.38]|2.25 [0.12, 3.47]|7|1.92 to 2.63|
|transfer|current|OrderHybrid.Combined|0.52 [-0.49, 1.22]|-2.40 [-3.69, -1.82]|0|-2.54 to -2.23|
|heat|matched|Cone.Combined|5.22 [3.73, 6.47]|4.83 [3.17, 5.91]|8|4.61 to 5.02|
|heat|practical|Cone.Native|5.22 [3.70, 6.47]|3.51 [0.81, 5.02]|8|3.07 to 4.00|
|heat|current|OrderDense.Contrast|-0.00 [-0.17, 0.00]|-2.61 [-3.91, -1.87]|0|-2.73 to -2.39|

### Where the improvement enters

All columns in the next table except the last two give skill against Hold. Native is the direct field. Full adds the common local action. The no-network control receives the same final rule as the primary. The next to last comparison uses the strongest reference native reader per panel. The last column gives the gain of the primary over Full. These ratios are not additive.

|Panel|Native|Full|No network|Primary|Native vs best direct|Primary vs Full|
|---|---|---|---|---|---|---|
|Room|77.31|70.64|79.52|90.71|0.73 [-10.87, 7.17]|68.36 [59.53, 76.98]|
|Benard10000|96.12|95.07|-3.09|96.12|25.58 [22.77, 27.71]|21.30 [14.10, 28.12]|
|Benard100000|87.30|81.74|-28.75|87.30|12.63 [10.53, 14.70]|30.43 [24.66, 35.31]|
|Benard1000000|31.76|32.21|-96.02|31.76|1.63 [-0.38, 2.95]|-0.67 [-1.85, 0.31]|
|transfer|74.52|70.16|18.45|81.22|3.05 [-1.77, 5.87]|37.06 [32.39, 42.17]|
|heat|71.73|69.68|-42.62|71.73|4.83 [3.17, 5.91]|6.76 [4.85, 8.44]|

### Instrument, direct estimate and policy

Each column shows skill against Hold. ExactFront uses the fitted response and falls back to zero. Sharp uses the narrow response, Pedestal the fixed broad component and Combined the freely fitted broad component. These three fall back to the proposed native field. Caution and Select are separate decisions applied to the combined estimate.

|Panel|Free.ExactFront|OrderDense.Sharp|OrderDense.Pedestal|OrderDense.Combined|OrderDense.Caution|OrderDense.Select|Cone.Combined|
|---|---|---|---|---|---|---|---|
|Room|84.97|87.47|90.26|90.71|90.10|90.64|90.63|
|Benard10000|0.00|96.12|96.12|96.12|96.10|96.12|94.79|
|Benard100000|0.00|87.30|87.30|87.30|83.65|85.42|85.09|
|Benard1000000|0.00|31.76|31.76|31.76|32.56|30.47|30.62|
|transfer|42.48|79.60|81.00|81.22|80.44|80.66|80.40|
|heat|0.00|71.73|71.73|71.73|70.77|70.67|70.17|

### Recovery decisions

Win is a strict improvement on Hold. Act is the fraction of nonzero forecasts. Prob is the predicted chance of a win. Skill uses the ratio of pooled means. Top half uses the registered selection separately per seed. Brier, ECE and AUC average within-seed scores, weighted by row count. A nonempty seed with undefined AUC makes that average unavailable.

|Panel|Subset|Act %|Prob %|Win %|Brier|ECE|AUC|Skill|Top half skill|
|---|---|---|---|---|---|---|---|---|---|
|Room|all|100.0|88.3|85.4|0.095|0.041|0.771|90.71|96.66|
|Room|active|100.0|88.3|85.4|0.095|0.041|0.771|90.71|96.66|
|Benard10000|all|100.0|95.2|100.0|0.006|0.048|NA|96.12|97.05|
|Benard10000|active|100.0|95.2|100.0|0.006|0.048|NA|96.12|97.05|
|Benard100000|all|100.0|82.6|90.1|0.100|0.095|0.662|87.30|90.56|
|Benard100000|active|100.0|82.6|90.1|0.100|0.095|0.662|87.30|90.56|
|Benard1000000|all|100.0|68.2|68.8|0.208|0.043|0.632|31.76|38.60|
|Benard1000000|active|100.0|68.2|68.8|0.208|0.043|0.632|31.76|38.60|

## 32,768 updates

|Panel|Skill|vs Trace|vs AKR|vs no network|vs matched|vs practical|vs current|
|---|---|---|---|---|---|---|---|
|Room|90.74|96.57 [95.01, 97.67]|90.78 [87.16, 93.55]|54.79 [45.69, 63.80]|-1.26 [-4.39, 0.16]|-1.61 [-4.65, -0.30]|-1.61 [-4.73, -0.70]|
|Benard10000|96.01|98.42 [98.30, 98.54]|97.48 [97.25, 97.67]|96.13 [95.81, 96.39]|25.81 [22.76, 28.36]|25.81 [22.04, 27.82]|-7.69 [-10.50, -4.57]|
|Benard100000|87.27|87.64 [86.76, 88.43]|87.44 [86.53, 88.25]|90.12 [89.33, 90.86]|13.12 [11.00, 15.51]|13.12 [11.00, 15.51]|-0.63 [-2.80, 0.00]|
|Benard1000000|32.40|35.91 [30.48, 40.77]|33.04 [27.08, 38.22]|65.51 [62.52, 68.31]|1.91 [0.24, 3.14]|0.59 [-2.13, 1.99]|-1.79 [-2.78, -1.12]|
|transfer|81.32|91.18 [89.90, 92.26]|83.07 [81.12, 84.76]|77.09 [75.17, 78.86]|3.68 [2.43, 4.56]|2.83 [0.93, 3.80]|-1.81 [-2.85, -1.37]|
|heat|71.89|81.72 [79.62, 83.90]|76.63 [74.41, 78.76]|80.29 [79.18, 81.46]|5.20 [3.87, 6.17]|4.22 [1.86, 5.45]|-1.87 [-2.81, -1.34]|

AKR is FullAKR.Native. Each following leader is a point minimizer. Ties can occur, including equivalence to Hold. The seed count and range after cluster omission here use the practical pool. Counts of physical groups describe the inventory and need not represent independent trials.

|Panel|Queries|Groups|Matched leader|Practical leader|Leader skill|Wins of 8|Omit one|
|---|---|---|---|---|---|---|---|
|Room|5760|36|WindowFree.Combined|ConeNoJet.Select|90.89|0|-2.34 to -1.15|
|Benard10000|3240|24|Cone.Combined|Cone.Native|94.62|8|25.35 to 26.17|
|Benard100000|3240|24|ConeNoJet.Combined|ConeNoJet.Contrast|85.35|8|12.47 to 13.41|
|Benard1000000|3240|24|Cone.Combined|Cone.Hard|32.00|5|0.21 to 1.11|

|Summary|Pool|Single best|vs single best|vs panel leaders|Wins of 8 vs panels|Omit one vs panels|
|---|---|---|---|---|---|---|
|transfer|matched|Cone.Combined|4.57 [3.34, 5.65]|3.68 [2.43, 4.56]|8|3.50 to 3.85|
|transfer|practical|Cone.Combined|4.57 [3.32, 5.65]|2.83 [0.93, 3.80]|8|2.55 to 3.16|
|transfer|current|OrderHybrid.Combined|-0.05 [-0.88, 0.71]|-1.81 [-2.85, -1.37]|0|-1.97 to -1.70|
|heat|matched|Cone.Combined|5.72 [4.40, 6.83]|5.20 [3.87, 6.17]|8|4.98 to 5.40|
|heat|practical|Cone.Native|5.72 [4.29, 6.82]|4.22 [1.86, 5.45]|8|3.85 to 4.64|
|heat|current|OrderDense.Native|0.00 [-0.69, 0.00]|-1.87 [-2.81, -1.34]|0|-1.98 to -1.72|

### Where the improvement enters

All columns in the next table except the last two give skill against Hold. Native is the direct field. Full adds the common local action. The no-network control receives the same final rule as the primary. The next to last comparison uses the strongest reference native reader per panel. The last column gives the gain of the primary over Full. These ratios are not additive.

|Panel|Native|Full|No network|Primary|Native vs best direct|Primary vs Full|
|---|---|---|---|---|---|---|
|Room|76.37|69.96|79.52|90.74|-1.86 [-11.94, 6.39]|69.18 [61.48, 77.10]|
|Benard10000|96.01|94.96|-3.09|96.01|25.81 [22.76, 28.36]|20.69 [13.36, 27.72]|
|Benard100000|87.27|81.99|-28.75|87.27|13.12 [11.00, 15.51]|29.33 [23.43, 34.25]|
|Benard1000000|32.40|32.43|-96.02|32.40|1.91 [0.24, 3.14]|-0.05 [-0.96, 0.79]|
|transfer|74.13|69.88|18.45|81.32|2.10 [-2.51, 5.75]|37.98 [33.68, 42.72]|
|heat|71.89|69.80|-42.62|71.89|5.20 [3.87, 6.17]|6.95 [5.20, 8.50]|

### Instrument, direct estimate and policy

Each column shows skill against Hold. ExactFront uses the fitted response and falls back to zero. Sharp uses the narrow response, Pedestal the fixed broad component and Combined the freely fitted broad component. These three fall back to the proposed native field. Caution and Select are separate decisions applied to the combined estimate.

|Panel|Free.ExactFront|OrderDense.Sharp|OrderDense.Pedestal|OrderDense.Combined|OrderDense.Caution|OrderDense.Select|Cone.Combined|
|---|---|---|---|---|---|---|---|
|Room|84.97|87.57|90.29|90.74|90.18|90.78|90.66|
|Benard10000|0.00|96.01|96.01|96.01|95.99|96.01|94.62|
|Benard100000|0.00|87.27|87.27|87.27|84.78|86.28|84.87|
|Benard1000000|0.00|32.40|32.40|32.40|32.97|31.36|31.08|
|transfer|42.48|79.73|81.09|81.32|80.71|81.00|80.42|
|heat|0.00|71.89|71.89|71.89|71.24|71.22|70.19|

### Recovery decisions

Win is a strict improvement on Hold. Act is the fraction of nonzero forecasts. Prob is the predicted chance of a win. Skill uses the ratio of pooled means. Top half uses the registered selection separately per seed. Brier, ECE and AUC average within-seed scores, weighted by row count. A nonempty seed with undefined AUC makes that average unavailable.

|Panel|Subset|Act %|Prob %|Win %|Brier|ECE|AUC|Skill|Top half skill|
|---|---|---|---|---|---|---|---|---|---|
|Room|all|100.0|88.6|85.7|0.094|0.041|0.770|90.74|96.40|
|Room|active|100.0|88.6|85.7|0.094|0.041|0.770|90.74|96.40|
|Benard10000|all|100.0|95.2|100.0|0.006|0.048|NA|96.01|96.96|
|Benard10000|active|100.0|95.2|100.0|0.006|0.048|NA|96.01|96.96|
|Benard100000|all|100.0|83.3|89.9|0.098|0.086|0.668|87.27|90.35|
|Benard100000|active|100.0|83.3|89.9|0.098|0.086|0.668|87.27|90.35|
|Benard1000000|all|100.0|69.5|69.7|0.207|0.053|0.622|32.40|39.07|
|Benard1000000|active|100.0|69.5|69.7|0.207|0.053|0.622|32.40|39.07|

## Mechanism checks at 300 training seconds

The full [paired](report/paired.csv), [contrast](report/contrasts.csv), [scale](report/projection.csv), [depth](report/depth.csv) and [stratified](report/strata_pool.csv) tables preserve both budgets.

Each cell gives the gain of OrderDense.Native over a frozen variant. A response to a perturbation alone cannot identify a physical mechanism.

|Panel|OrderDense.Rewind|OrderDense.ReverseDepth|OrderDense.NoCoarse|OrderDense.OrderNoCycle|OrderDense.OrderNoPhase|OrderDense.OrderStatic|
|---|---|---|---|---|---|---|
|Room|77.55 [72.84, 81.39]|78.44 [73.15, 82.67]|52.13 [45.59, 58.17]|65.28 [59.83, 70.06]|62.10 [55.78, 67.67]|78.47 [73.90, 82.16]|
|Benard10000|93.73 [92.82, 94.42]|95.05 [94.04, 95.82]|92.38 [91.03, 93.35]|77.93 [75.62, 79.92]|56.70 [51.40, 61.02]|95.70 [95.10, 96.16]|
|Benard100000|80.06 [78.39, 81.53]|87.91 [86.53, 88.92]|69.41 [66.79, 71.74]|63.53 [60.83, 65.63]|48.44 [44.32, 52.18]|87.83 [86.89, 88.63]|
|Benard1000000|17.05 [12.37, 21.30]|39.26 [33.16, 44.41]|8.91 [6.69, 11.34]|8.57 [5.50, 11.19]|5.35 [2.69, 7.68]|39.74 [35.07, 43.92]|
|transfer|70.09 [67.12, 72.59]|75.00 [71.99, 77.54]|50.61 [47.37, 53.51]|52.68 [49.42, 55.61]|46.41 [42.22, 50.37]|75.50 [72.97, 77.61]|
|heat|59.19 [56.55, 61.48]|71.33 [68.81, 73.51]|49.31 [47.19, 51.29]|33.23 [30.26, 35.67]|19.74 [16.91, 22.34]|72.44 [70.40, 74.19]|

Native depth diagnostics use all four temporal increments for OrderDense. Temporal scores compare component RMS to zero. Phase scores concern the first harmonic and are unavailable without support. They are distinct from the final increment and from the decision rule.

|Panel|Depth|Skill|DC|First|Nyquist|Coherence|Absolute|Relative|Quadrature|
|---|---|---|---|---|---|---|---|---|---|
|Room|1|76.095|36.959|62.824|63.665|0.928|0.960|1.000|NA|
|Room|5|73.840|60.886|62.736|58.314|0.928|0.956|0.928|0.745|
|Benard10000|1|95.891|96.518|66.931|61.444|0.944|0.905|1.000|NA|
|Benard10000|5|95.099|96.677|60.141|54.353|0.918|0.896|0.899|0.136|
|Benard100000|1|87.608|89.235|71.019|67.078|0.958|0.920|1.000|NA|
|Benard100000|5|82.981|87.573|59.948|59.466|0.916|0.874|0.855|0.714|
|Benard1000000|1|46.589|45.902|28.276|25.417|0.697|0.652|1.000|NA|
|Benard1000000|5|30.756|38.479|12.938|9.425|0.538|0.460|0.410|0.377|

Each of four orthogonal field components is assessed on its own. Signed limit fits one scalar with knowledge of each true target. It is a retrospective direction diagnostic, unavailable at inference. Cosines exclude zero support. A high value of the limit for the one-dimensional mean is automatic on nonzero predictions.

|Panel|Component|Native skill|Native cosine|Native signed limit|Full skill|Final skill|Final active %|
|---|---|---|---|---|---|---|---|
|Room|mean|78.092|0.738|100.000|68.57|89.43|100.0|
|Room|row|73.590|0.578|86.171|67.98|88.73|100.0|
|Room|column|78.377|0.581|88.703|72.78|92.63|100.0|
|Room|interaction|75.425|0.362|83.338|71.67|90.89|100.0|
|Benard10000|mean|96.852|0.971|100.000|96.40|96.85|100.0|
|Benard10000|row|92.294|0.972|96.854|91.41|92.29|100.0|
|Benard10000|column|95.254|0.992|97.775|93.25|95.25|100.0|
|Benard10000|interaction|85.594|0.864|89.632|84.46|85.59|100.0|
|Benard100000|mean|90.071|0.841|100.000|85.13|90.07|100.0|
|Benard100000|row|76.579|0.822|89.353|70.95|76.58|100.0|
|Benard100000|column|87.010|0.858|92.507|80.57|87.01|100.0|
|Benard100000|interaction|78.522|0.667|84.436|71.28|78.52|100.0|
|Benard1000000|mean|39.558|0.534|100.000|39.61|39.56|100.0|
|Benard1000000|row|10.540|0.467|61.533|12.97|10.54|100.0|
|Benard1000000|column|30.586|0.572|61.179|31.05|30.59|100.0|
|Benard1000000|interaction|12.330|0.430|38.380|13.72|12.33|100.0|

### Retrained controls and nominal conditions

|Panel|OrderNoCycle.Native|OrderNoPhase.Native|OrderNoLift.Native|OrderHybrid.Native|AxisMulti.Native|Cone.Native|
|---|---|---|---|---|---|---|
|Room|8.97 [4.95, 12.69]|8.08 [4.38, 11.86]|23.54 [6.95, 39.14]|-7.56 [-12.73, -2.83]|7.54 [3.50, 12.25]|13.70 [-0.17, 25.53]|
|Benard10000|17.36 [14.85, 20.02]|9.66 [6.36, 12.89]|15.44 [11.79, 18.98]|-11.23 [-13.79, -8.70]|16.23 [13.68, 18.99]|25.58 [22.89, 28.03]|
|Benard100000|14.81 [13.01, 16.60]|9.06 [6.87, 11.28]|14.00 [11.74, 16.31]|-1.76 [-4.06, 0.48]|10.78 [9.00, 12.43]|14.79 [12.42, 17.17]|
|Benard1000000|3.05 [1.19, 4.73]|1.01 [-0.35, 2.27]|5.23 [3.09, 7.16]|2.27 [0.90, 3.58]|4.24 [2.65, 5.72]|1.63 [-0.10, 3.29]|
|transfer|7.21 [5.24, 9.08]|5.19 [3.37, 7.10]|15.25 [6.96, 25.03]|-2.56 [-5.15, -0.33]|6.63 [4.55, 9.00]|9.19 [2.96, 15.89]|
|heat|5.75 [4.10, 7.24]|2.73 [1.53, 3.80]|7.16 [5.34, 8.87]|1.14 [-0.11, 2.30]|5.89 [4.57, 7.13]|5.22 [3.78, 6.64]|

These are gains of the native estimator over retrained alternatives. Training a different width or loss changes the interpretation of an ablation. The following subgroups are descriptive. Positive seeds are counted against the lowest risk practical control by seed.

|Panel|Condition|Windows|Primary skill|Practical leader|Leader skill|Gain|Positive seeds|
|---|---|---|---|---|---|---|---|
|Room|stride3|2880|94.99|WindowFree.Combined|95.24|-5.09|0|
|Room|early|2880|93.87|TravelBig.Combined|93.90|-0.45|0|
|Room|stride3_early|1440|97.71|Aperture.Select|97.73|-0.90|0|
|Room|late|2880|63.63|WindowFree.Native|65.28|-4.74|0|
|Room|stride3_late|1440|71.78|Window.Native|75.51|-15.26|0|
|Room|stride5|2880|87.89|ConeNoJet.Combined|88.01|-1.01|0|
|Room|stride5_early|1440|91.34|TravelBig.Select|91.38|-0.44|0|
|Room|stride5_late|1440|58.25|WindowFree.Combined|59.21|-2.33|0|
|Benard10000|width60|1080|94.75|Cone.Native|93.75|16.01|8|
|Benard10000|dt030|1080|96.22|ConeNoJet.Native|95.57|14.74|8|
|Benard10000|width60_dt030|360|94.55|Cone.Solo|94.13|7.17|6|
|Benard10000|dt075|1080|96.81|ConeNoJet.Contrast|95.93|21.49|8|
|Benard10000|width60_dt075|360|95.51|Cone.Contrast|94.72|15.12|8|
|Benard10000|dt150|1080|95.76|Cone.Native|94.10|28.16|8|
|Benard10000|width60_dt150|360|94.41|Cone.Native|93.19|17.87|8|
|Benard10000|width40|1080|96.16|Cone.Native|94.67|28.01|8|
|Benard10000|width40_dt030|360|96.37|ConeNoJet.Solo|95.68|16.06|8|
|Benard10000|width40_dt075|360|96.85|Cone.Contrast|95.92|22.73|8|
|Benard10000|width40_dt150|360|95.78|Cone.Native|93.91|30.68|8|
|Benard10000|width20|1080|97.58|ConePure.Identified|96.21|36.04|8|
|Benard10000|width20_dt030|360|97.88|ConeNoJet.Hard|97.45|16.92|7|
|Benard10000|width20_dt075|360|98.17|ConeNoJet.Identified|97.64|22.48|8|
|Benard10000|width20_dt150|360|97.21|ConePure.Identified|95.44|38.94|8|
|Benard100000|width60|1080|81.27|ConeNoJet.Contrast|78.48|13.00|8|
|Benard100000|dt030|1080|87.28|ConeNoJet.Contrast|84.88|15.85|8|
|Benard100000|width60_dt030|360|81.49|ConeNoJet.Native|77.92|16.19|8|
|Benard100000|dt075|1080|88.05|ConeNoJet.Native|86.48|11.61|8|
|Benard100000|width60_dt075|360|82.17|ConeNoJet.Contrast|79.81|11.69|8|
|Benard100000|dt150|1080|86.93|ConeNoJet.Native|85.07|12.45|8|
|Benard100000|width60_dt150|360|80.79|ConeNoJet.Contrast|77.93|12.96|8|
|Benard100000|width40|1080|87.40|ConeNoJet.Native|85.46|13.33|8|
|Benard100000|width40_dt030|360|86.88|ConeNoJet.Native|84.62|14.74|8|
|Benard100000|width40_dt075|360|88.06|ConeNoJet.Native|86.53|11.30|8|
|Benard100000|width40_dt150|360|87.18|ConeNoJet.Native|85.09|13.96|8|
|Benard100000|width20|1080|93.91|ConeNoJet.Contrast|93.25|9.73|8|
|Benard100000|width20_dt030|360|94.16|ConeNoJet.Contrast|92.94|17.25|8|
|Benard100000|width20_dt075|360|94.59|ConeNoJet.Native|93.86|12.02|8|
|Benard100000|width20_dt150|360|93.52|ConeNoJet.Contrast|93.01|7.26|7|
|Benard1000000|width60|1080|4.70|Window.WideKL|9.63|-5.45|0|
|Benard1000000|dt030|1080|30.43|Cone.NoWitness|29.15|1.81|6|
|Benard1000000|width60_dt030|360|1.82|Window.WideKL|4.77|-3.10|0|
|Benard1000000|dt075|1080|32.58|Cone.Hard|32.28|0.45|4|
|Benard1000000|width60_dt075|360|3.59|Window.WideKL|8.50|-5.37|0|
|Benard1000000|dt150|1080|31.61|ConeFree.Caution|32.51|-1.33|0|
|Benard1000000|width60_dt150|360|5.86|Cone.Solo|11.48|-6.35|0|
|Benard1000000|width40|1080|29.00|ConeFree.Full|28.41|0.83|4|
|Benard1000000|width40_dt030|360|26.18|ConePure.Identified|23.38|3.65|7|
|Benard1000000|width40_dt075|360|28.52|ConeFree.Full|26.68|2.52|5|
|Benard1000000|width40_dt150|360|29.83|ConeFree.Full|30.66|-1.20|0|
|Benard1000000|width20|1080|66.89|ConeFree.Native|66.43|1.34|4|
|Benard1000000|width20_dt030|360|69.04|WindowFree.Native|68.80|0.80|4|
|Benard1000000|width20_dt075|360|71.79|WindowFree.Contrast|70.92|3.02|6|
|Benard1000000|width20_dt150|360|63.98|ConeFree.Native|64.01|-0.10|1|

## Resource account

The 384 shared paths used 32.661 summed fit hours and 32.671 summed hours under the recorded total path timers. The eight prediction jobs used 1.629 summed hours. These figures are not wall time. Each path enters once. Consult [training](report/training.csv), [stages](report/stages.csv) and [inference](report/inference.csv) for the separate timings.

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
