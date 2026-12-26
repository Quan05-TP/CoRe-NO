# H38 prospective results for Cone.Supported

[Decision](DECISION.md) · [Scoring](SCORING.md) · [Verified return](return.json) · [Tables](report/) · [Reproduction](../frontier36/tables.py)

**Primary transfer criterion failed.** The required rows are Room, Benard10000, Benard100000, Benard1000000, heat, transfer. Every one must beat matched and practical at both training budgets, with eight positive seed gains and a positive lower bound. Current adds new models and ablations. All includes even perturbed inputs.

Each query uses 75 exterior reports through frame 4. Error is the spatial RMS of the center 4 by 4 increment from frame 5 to 6, averaged over queries and seeds. Skill measures percent error reduction against Hold. Gains measure percent error reduction against the named comparator. Positive favors the row's primary. Compounds use the registered weighted mean of panel risks normalized by Hold. Each pool reselects the best comparator by panel, fitted seed and paired draw. Bracketed ranges give pointwise 95% intervals from 10,000 paired draws. Descriptive panels have no such intervals. NA denotes unavailable values. Very small values may round to signed zero.

Matched contains 34 readers with the same decision rule. Practical contains 560 controls including Hold. Current has 829. Versions often share weights. The two clocks use checkpoints of the same training path. Comparisons with different prediction runtimes do not establish equal total computation.

Transfer gives Room half the weight and each of the three related temperature conditions a sixth. Air, Piv, Mantle and the measured summary are descriptive. The three Rayleigh numbers are regimes of the same equations.

|Pool|Stable primary rows|Stable replicated panels|Stable replicated panel names|
|---|---|---|---|
|hold|6/6|4/4|Room, Benard10000, Benard100000, Benard1000000|
|trace|6/6|4/4|Room, Benard10000, Benard100000, Benard1000000|
|neural|5/6|3/4|Room, Benard100000, Benard1000000|
|matched|0/6|0/4|None|
|practical|0/6|0/4|None|
|current|0/6|0/4|None|
|all|0/6|0/4|None|

The neural row compares the full primary with Free.Supported, which omits the neural input. The first count includes the required summaries. Neither count is a count of independent PDEs.

## 300 training seconds

|Panel|Skill|vs Trace|vs AKR|vs no network|vs matched|vs practical|vs current|
|---|---|---|---|---|---|---|---|
|Room|41.64|78.19 [75.39, 80.90]|42.38 [32.40, 50.37]|35.34 [30.43, 40.53]|3.34 [-0.36, 6.86]|0.17 [-3.48, 3.41]|-3.37 [-7.50, -1.09]|
|Benard10000|47.65|80.25 [77.35, 83.04]|81.94 [79.53, 84.30]|1.87 [-1.27, 5.05]|1.55 [-2.50, 4.48]|-35.96 [-44.61, -28.93]|-35.96 [-44.61, -28.93]|
|Benard100000|21.49|23.55 [20.42, 26.58]|22.75 [19.90, 25.48]|5.30 [3.55, 7.15]|0.24 [-1.27, 1.19]|-3.23 [-7.39, -1.06]|-3.51 [-8.32, -1.45]|
|Benard1000000|5.87|8.86 [5.62, 12.31]|7.44 [4.74, 10.25]|3.33 [1.40, 5.05]|-0.15 [-2.09, 1.02]|-2.06 [-4.26, -0.86]|-2.35 [-4.81, -1.29]|
|transfer|33.32|68.59 [66.63, 70.69]|49.81 [45.24, 54.12]|20.68 [18.04, 23.41]|1.70 [-0.19, 3.28]|-4.68 [-6.87, -3.10]|-6.49 [-8.72, -5.60]|
|heat|25.00|52.24 [48.91, 56.40]|54.38 [50.47, 58.71]|3.69 [2.38, 5.05]|0.38 [-0.80, 0.94]|-8.80 [-10.90, -8.11]|-9.05 [-11.42, -8.32]|
|Air|35.46|79.70|35.46|19.66|0.25|-1.13|-2.56|
|Piv|-0.82|29.38|-0.74|-0.20|-0.21|-0.89|-0.89|
|Mantle|-11.73|32.45|-11.29|-7.17|-9.63|-11.78|-11.80|
|measured|17.32|64.11|17.35|8.61|-0.03|-0.99|-1.54|

AKR is FullAKR.Native. Each following leader is a point minimizer. Ties can occur, including equivalence to Hold. The seed count and range after cluster omission here use the practical pool. Counts of physical groups describe the inventory and need not represent independent trials.

|Panel|Queries|Groups|Matched leader|Practical leader|Leader skill|Wins of 8|Omit one|
|---|---|---|---|---|---|---|---|
|Room|5120|32|March.Supported|March.Solo|41.54|4|-0.82 to 0.57|
|Air|5760|1|March.Supported|March.Nominal|36.18|3|NA|
|Piv|513|3|Cross.Supported|Ridge.Native|0.07|0|NA|
|Benard10000|1620|12|FloorAux.Supported|Free.Edge|61.49|0|-38.40 to -33.54|
|Benard100000|1620|12|March.Supported|March.Identified|23.94|0|-4.08 to -2.68|
|Benard1000000|1620|12|Branch.Supported|Branch.Identified|7.76|0|-2.47 to -1.74|
|Mantle|45|1|Conv.Supported|Ridge.Native|0.05|0|NA|

|Summary|Pool|Single best|vs single best|vs panel leaders|Wins of 8 vs panels|Omit one vs panels|
|---|---|---|---|---|---|---|
|transfer|matched|March.Supported|2.32 [0.58, 4.00]|1.70 [-0.19, 3.28]|7|1.02 to 1.89|
|transfer|practical|March.NoWitness|2.32 [0.18, 3.67]|-4.68 [-6.87, -3.10]|0|-5.30 to -4.48|
|transfer|current|Cone.OneBand|-0.43 [-2.23, -0.31]|-6.49 [-8.72, -5.60]|0|-6.75 to -6.15|
|heat|matched|FloorAux.Supported|1.06 [-0.23, 1.81]|0.38 [-0.80, 0.94]|3|0.09 to 0.58|
|heat|practical|March.Identified|-2.99 [-7.10, -1.61]|-8.80 [-10.90, -8.11]|0|-9.13 to -8.54|
|heat|current|ConeNoScale.Identified|-4.17 [-7.42, -2.95]|-9.05 [-11.42, -8.32]|0|-9.45 to -8.80|
|measured|matched|March.Supported|0.11|-0.03|4|NA|
|measured|practical|March.Hard|-0.07|-0.99|0|NA|
|measured|current|WindowFree.Hard|-0.66|-1.54|0|NA|

### Where the improvement enters

All columns in the next table except the last two give skill against Hold. Native is the direct field. Full adds the common local action. The no-network control receives the same final rule as the primary. The next to last comparison uses the strongest reference native reader per panel. The last column gives the gain of the primary over Full. These ratios are not additive.

|Panel|Native|Full|No network|Primary|Native vs best direct|Primary vs Full|
|---|---|---|---|---|---|---|
|Room|38.85|38.02|9.74|41.64|3.16 [-2.38, 6.62]|5.85 [4.57, 7.41]|
|Benard10000|49.13|50.98|46.65|47.65|4.50 [-1.56, 9.97]|-6.80 [-8.83, -4.74]|
|Benard100000|19.38|22.49|17.10|21.49|-2.23 [-4.75, -0.22]|-1.30 [-3.37, 0.24]|
|Benard1000000|2.32|5.52|2.62|5.87|-3.50 [-6.92, -0.90]|0.36 [-0.42, 1.14]|
|transfer|31.23|32.18|15.93|33.32|0.80 [-1.97, 2.44]|1.69 [0.73, 2.80]|
|heat|23.61|26.33|22.12|25.00|-1.17 [-2.75, -0.13]|-1.81 [-2.81, -0.92]|
|Air|32.27|35.83|19.67|35.46|-5.00|-0.58|
|Piv|-6.98|-2.56|-0.62|-0.82|-5.77|1.69|
|Mantle|-24.04|-19.08|-4.26|-11.73|-23.55|6.17|
|measured|12.64|16.64|9.53|17.32|-5.47|0.82|

### Recovery decisions

Win is a strict improvement on Hold. Act is the fraction of nonzero forecasts. Prob is the predicted chance of a win. Skill uses the ratio of pooled means. Top half uses the registered selection separately per seed. Brier, ECE and AUC average within-seed scores, weighted by row count. A nonempty seed with undefined AUC makes that average unavailable.

|Panel|Subset|Act %|Prob %|Win %|Brier|ECE|AUC|Skill|Top half skill|
|---|---|---|---|---|---|---|---|---|---|
|Room|all|93.2|77.7|76.5|0.100|0.094|0.924|41.64|65.21|
|Room|active|100.0|83.4|82.1|0.107|0.101|0.893|42.59|66.12|
|Air|all|94.0|70.2|69.2|0.171|0.018|0.728|35.46|52.23|
|Air|active|100.0|74.6|73.6|0.182|0.020|0.663|36.69|53.30|
|Piv|all|60.9|39.0|29.6|0.171|0.097|0.763|-0.82|-1.35|
|Piv|active|100.0|63.9|48.6|0.281|0.159|0.466|-1.15|-2.17|
|Benard10000|all|97.8|76.0|90.0|0.090|0.140|0.768|47.65|68.87|
|Benard10000|active|100.0|77.7|92.0|0.092|0.143|0.704|50.21|69.18|
|Benard100000|all|81.2|57.9|58.3|0.155|0.023|0.810|21.49|37.31|
|Benard100000|active|100.0|71.2|71.7|0.191|0.028|0.655|25.34|42.97|
|Benard1000000|all|76.3|53.3|45.9|0.192|0.078|0.737|5.87|9.08|
|Benard1000000|active|100.0|69.9|60.2|0.252|0.103|0.531|6.82|10.64|
|Mantle|all|82.8|58.3|25.0|0.323|0.333|0.520|-11.73|-19.18|
|Mantle|active|100.0|70.4|30.2|0.390|0.402|0.376|-13.06|-21.16|

## 32,768 updates

|Panel|Skill|vs Trace|vs AKR|vs no network|vs matched|vs practical|vs current|
|---|---|---|---|---|---|---|---|
|Room|42.56|78.53 [75.73, 81.28]|43.29 [33.20, 51.34]|36.36 [31.55, 41.57]|4.79 [1.45, 7.43]|1.73 [-1.55, 4.22]|-4.29 [-8.58, -1.84]|
|Benard10000|48.10|80.42 [77.69, 83.12]|82.10 [79.77, 84.41]|2.72 [-0.37, 5.71]|3.42 [-0.26, 5.70]|-34.78 [-43.90, -27.62]|-34.78 [-43.90, -27.62]|
|Benard100000|22.10|24.15 [20.95, 27.26]|23.35 [20.42, 26.17]|6.03 [4.51, 7.71]|1.09 [-0.54, 1.95]|-2.30 [-6.40, -0.49]|-2.57 [-7.47, -1.20]|
|Benard1000000|6.13|9.12 [5.87, 12.60]|7.70 [5.04, 10.54]|3.60 [1.56, 5.39]|0.11 [-1.59, 1.25]|-1.80 [-3.96, -0.64]|-2.44 [-4.69, -1.26]|
|transfer|34.00|68.91 [66.94, 71.02]|50.32 [45.78, 54.64]|21.49 [18.88, 24.20]|2.82 [1.04, 3.93]|-3.60 [-5.69, -2.34]|-6.64 [-9.05, -5.63]|
|heat|25.44|52.52 [49.23, 56.61]|54.65 [50.72, 58.97]|4.26 [2.91, 5.62]|1.24 [0.00, 1.73]|-8.12 [-10.19, -7.39]|-8.53 [-10.83, -7.79]|
|Air|36.00|79.87|36.00|20.34|1.31|-0.08|-2.49|
|Piv|-0.91|29.31|-0.83|-0.29|-0.28|-0.98|-0.98|
|Mantle|-10.73|33.05|-10.29|-6.21|-8.75|-10.78|-10.79|
|measured|17.55|64.21|17.58|8.87|0.34|-0.63|-1.56|

AKR is FullAKR.Native. Each following leader is a point minimizer. Ties can occur, including equivalence to Hold. The seed count and range after cluster omission here use the practical pool. Counts of physical groups describe the inventory and need not represent independent trials.

|Panel|Queries|Groups|Matched leader|Practical leader|Leader skill|Wins of 8|Omit one|
|---|---|---|---|---|---|---|---|
|Room|5120|32|March.Supported|March.Solo|41.55|6|0.77 to 2.14|
|Air|5760|1|March.Supported|March.Nominal|36.06|1|NA|
|Piv|513|3|Cross.Supported|Ridge.Native|0.07|0|NA|
|Benard10000|1620|12|FloorAux.Supported|Free.Edge|61.49|0|-37.37 to -32.18|
|Benard100000|1620|12|March.Supported|March.Identified|23.85|0|-3.07 to -1.79|
|Benard1000000|1620|12|Branch.Supported|Branch.Identified|7.79|0|-2.18 to -1.41|
|Mantle|45|1|Conv.Supported|Ridge.Native|0.05|0|NA|

|Summary|Pool|Single best|vs single best|vs panel leaders|Wins of 8 vs panels|Omit one vs panels|
|---|---|---|---|---|---|---|
|transfer|matched|March.Supported|3.29 [1.75, 4.67]|2.82 [1.04, 3.93]|8|2.20 to 3.03|
|transfer|practical|March.Supported|3.29 [1.41, 4.41]|-3.60 [-5.69, -2.34]|0|-4.22 to -3.39|
|transfer|current|Cone.OneBand|-0.33 [-1.99, -0.26]|-6.64 [-9.05, -5.63]|0|-6.84 to -5.99|
|heat|matched|FloorAux.Supported|1.72 [0.45, 2.39]|1.24 [0.00, 1.73]|6|1.01 to 1.40|
|heat|practical|March.Identified|-2.19 [-6.28, -0.77]|-8.12 [-10.19, -7.39]|0|-8.45 to -7.87|
|heat|current|Cone.Identified|-4.24 [-6.92, -2.98]|-8.53 [-10.83, -7.79]|0|-8.87 to -8.20|
|measured|matched|March.Supported|0.50|0.34|6|NA|
|measured|practical|March.Hard|0.30|-0.63|0|NA|
|measured|current|WindowFree.Hard|-0.66|-1.56|0|NA|

### Where the improvement enters

All columns in the next table except the last two give skill against Hold. Native is the direct field. Full adds the common local action. The no-network control receives the same final rule as the primary. The next to last comparison uses the strongest reference native reader per panel. The last column gives the gain of the primary over Full. These ratios are not additive.

|Panel|Native|Full|No network|Primary|Native vs best direct|Primary vs Full|
|---|---|---|---|---|---|---|
|Room|41.07|39.05|9.74|42.56|6.69 [0.95, 8.79]|5.76 [4.46, 7.37]|
|Benard10000|50.18|51.89|46.65|48.10|6.31 [-1.44, 13.12]|-7.88 [-10.34, -5.35]|
|Benard100000|21.32|23.14|17.10|22.10|0.11 [-2.24, 1.99]|-1.35 [-3.43, 0.19]|
|Benard1000000|3.82|5.76|2.62|6.13|-2.41 [-5.29, 0.05]|0.39 [-0.45, 1.23]|
|transfer|33.09|32.99|15.93|34.00|3.33 [0.44, 4.53]|1.51 [0.52, 2.67]|
|heat|25.11|26.93|22.12|25.44|0.52 [-1.55, 2.26]|-2.04 [-3.08, -1.09]|
|Air|34.20|36.55|19.67|36.00|-1.77|-0.85|
|Piv|-5.65|-2.51|-0.62|-0.91|-4.44|1.57|
|Mantle|-19.24|-17.36|-4.26|-10.73|-18.78|5.65|
|measured|14.28|17.02|9.53|17.55|-3.40|0.64|

### Recovery decisions

Win is a strict improvement on Hold. Act is the fraction of nonzero forecasts. Prob is the predicted chance of a win. Skill uses the ratio of pooled means. Top half uses the registered selection separately per seed. Brier, ECE and AUC average within-seed scores, weighted by row count. A nonempty seed with undefined AUC makes that average unavailable.

|Panel|Subset|Act %|Prob %|Win %|Brier|ECE|AUC|Skill|Top half skill|
|---|---|---|---|---|---|---|---|---|---|
|Room|all|93.4|77.8|76.8|0.099|0.094|0.925|42.56|64.58|
|Room|active|100.0|83.4|82.2|0.106|0.101|0.895|43.39|66.02|
|Air|all|94.1|70.6|70.2|0.167|0.016|0.728|36.00|52.96|
|Air|active|100.0|75.1|74.7|0.178|0.017|0.661|37.29|53.94|
|Piv|all|61.1|39.1|29.8|0.173|0.096|0.760|-0.91|-1.50|
|Piv|active|100.0|64.0|48.9|0.283|0.158|0.462|-1.27|-2.24|
|Benard10000|all|98.0|76.2|90.0|0.091|0.139|0.764|48.10|69.57|
|Benard10000|active|100.0|77.8|91.9|0.093|0.142|0.704|50.57|69.83|
|Benard100000|all|82.1|58.7|60.2|0.152|0.026|0.809|22.10|37.97|
|Benard100000|active|100.0|71.6|73.4|0.185|0.031|0.652|25.99|43.13|
|Benard1000000|all|77.7|54.3|46.9|0.194|0.076|0.736|6.13|9.59|
|Benard1000000|active|100.0|70.0|60.3|0.250|0.097|0.545|7.07|11.28|
|Mantle|all|83.6|59.0|25.3|0.330|0.342|0.499|-10.73|-17.26|
|Mantle|active|100.0|70.6|30.2|0.394|0.409|0.356|-12.03|-19.95|

## Mechanism checks at 300 training seconds

The full [paired](report/paired.csv), [contrast](report/contrasts.csv), [scale](report/projection.csv), [depth](report/depth.csv) and [stratified](report/strata_pool.csv) tables preserve both budgets.

Each cell gives the gain of Cone.Native over a frozen variant. A response to a perturbation alone cannot identify a physical mechanism.

|Panel|Cone.Flip|Cone.Delay|Cone.Advance|Cone.NoCone|Cone.NoPhase|Cone.NoSkip|
|---|---|---|---|---|---|---|
|Room|42.02 [33.69, 49.68]|26.78 [20.14, 33.57]|23.74 [18.91, 29.11]|39.32 [28.56, 47.99]|12.57 [9.34, 16.29]|-0.62 [-1.86, 0.45]|
|Benard10000|37.82 [31.53, 43.32]|3.00 [0.17, 5.25]|1.32 [-2.23, 4.85]|48.04 [40.84, 54.40]|-0.51 [-1.39, 0.40]|2.26 [1.28, 3.43]|
|Benard100000|17.19 [13.53, 20.81]|0.30 [-0.49, 1.19]|1.88 [0.95, 2.89]|19.14 [14.49, 23.68]|1.06 [0.02, 2.18]|-0.12 [-0.48, 0.21]|
|Benard1000000|4.23 [1.00, 7.93]|-0.80 [-1.43, -0.18]|0.97 [0.43, 1.45]|2.38 [-1.33, 6.39]|0.33 [-0.63, 1.33]|-1.02 [-1.56, -0.57]|
|transfer|30.95 [26.47, 35.08]|14.17 [11.07, 17.23]|12.75 [10.61, 15.03]|31.23 [25.74, 35.74]|6.21 [4.78, 7.73]|-0.25 [-0.90, 0.23]|
|heat|18.49 [16.20, 20.37]|0.45 [-0.27, 1.06]|1.37 [0.52, 2.26]|23.01 [20.34, 25.10]|0.40 [-0.08, 0.88]|0.04 [-0.34, 0.44]|
|Air|34.72|14.73|16.57|31.63|14.11|-0.52|
|Piv|-3.93|-0.95|0.13|-6.53|-0.23|-0.71|
|Mantle|-13.78|-5.23|0.01|-21.86|-0.80|-1.17|
|measured|15.47|5.77|7.22|12.42|5.86|-0.63|

Native depth diagnostics use all four temporal increments for Cone. Temporal scores compare component RMS to zero. Phase scores concern the first harmonic and are unavailable without support. They are distinct from the final increment and from the decision rule.

|Panel|Depth|Skill|DC|First|Nyquist|Coherence|Absolute|Relative|Quadrature|
|---|---|---|---|---|---|---|---|---|---|
|Room|1|52.873|19.316|37.280|29.589|0.795|0.853|1.000|NA|
|Room|5|39.193|-3.711|11.666|11.487|0.536|0.756|0.580|0.031|
|Air|1|54.333|36.517|54.034|47.104|0.890|0.866|1.000|NA|
|Air|5|41.486|26.599|45.810|37.950|0.844|0.777|0.833|0.573|
|Piv|1|9.471|8.062|13.105|6.051|0.518|0.442|1.000|NA|
|Piv|5|-4.626|-11.205|-4.608|-0.933|0.088|0.057|0.070|0.167|
|Benard10000|1|68.942|65.636|-8.442|-14.808|0.472|0.531|1.000|NA|
|Benard10000|5|49.340|47.075|-44.126|-44.531|0.158|0.216|0.223|-0.063|
|Benard100000|1|57.285|56.941|40.279|40.358|0.818|0.769|1.000|NA|
|Benard100000|5|18.823|22.120|6.036|0.628|0.461|0.371|0.578|0.507|
|Benard1000000|1|36.075|37.531|21.820|21.210|0.635|0.557|1.000|NA|
|Benard1000000|5|4.243|11.493|-10.606|-45.621|0.260|0.245|0.306|0.272|
|Mantle|1|-22.087|-30.997|-4.305|-32.271|0.361|0.323|1.000|NA|
|Mantle|5|-13.015|-16.156|-8.559|-4.550|-0.056|0.053|0.005|-0.029|

Each of four orthogonal field components is assessed on its own. Signed limit fits one scalar with knowledge of each true target. It is a retrospective direction diagnostic, unavailable at inference. Cosines exclude zero support. A high value of the limit for the one-dimensional mean is automatic on nonzero predictions.

|Panel|Component|Native skill|Native cosine|Native signed limit|Full skill|Final skill|Final active %|
|---|---|---|---|---|---|---|---|
|Room|mean|36.244|0.687|100.000|39.97|43.83|93.2|
|Room|row|37.077|0.528|71.011|33.68|38.58|93.2|
|Room|column|37.975|0.537|66.355|35.66|38.86|93.2|
|Room|interaction|40.825|0.326|61.042|38.98|42.21|93.2|
|Air|mean|32.379|0.420|100.000|36.62|35.42|94.0|
|Air|row|15.942|0.270|65.641|22.25|24.92|94.0|
|Air|column|35.731|0.450|66.591|37.35|37.55|94.0|
|Air|interaction|31.225|0.328|57.060|34.13|35.12|94.0|
|Piv|mean|-16.083|0.020|100.000|-5.38|-0.78|60.9|
|Piv|row|-7.048|0.033|31.876|-3.26|-1.29|60.9|
|Piv|column|-5.959|0.003|32.757|-2.48|-1.27|60.9|
|Piv|interaction|-2.347|0.010|12.815|-0.74|-0.26|60.9|
|Benard10000|mean|59.518|0.708|100.000|62.27|58.59|97.8|
|Benard10000|row|25.328|0.670|81.676|27.76|28.94|97.8|
|Benard10000|column|36.281|0.725|69.958|36.60|33.51|97.8|
|Benard10000|interaction|15.983|0.545|51.007|14.27|13.88|97.8|
|Benard100000|mean|26.383|0.386|100.000|30.46|28.06|81.2|
|Benard100000|row|0.139|0.305|64.381|11.22|14.65|81.2|
|Benard100000|column|14.926|0.399|50.894|15.93|15.41|81.2|
|Benard100000|interaction|3.472|0.308|30.781|5.50|6.63|81.2|
|Benard1000000|mean|6.063|0.183|100.000|9.74|10.06|76.3|
|Benard1000000|row|-7.710|0.268|54.894|0.87|2.62|76.3|
|Benard1000000|column|0.338|0.244|35.034|2.71|3.58|76.3|
|Benard1000000|interaction|-4.112|0.243|21.008|-0.43|0.27|76.3|
|Mantle|mean|-21.422|-0.150|100.000|-18.21|-10.57|82.8|
|Mantle|row|-13.431|-0.000|50.856|-10.29|-5.38|82.8|
|Mantle|column|-33.165|0.063|31.908|-26.26|-17.22|82.8|
|Mantle|interaction|-11.015|0.024|18.829|-7.74|-4.35|82.8|

### Source support and observed wins

Groups of nonzero forecasts use thresholds .005, .025 and .075 on the source lower improvement proxy. Aggregation weights each seed by its number of events. Mass is the fraction of all panel forecasts. The regret column compares with an oracle choosing Hold or Full for each example, as percent of local Hold error. It can be negative. This oracle is not the best arbitrary point estimate.

|Panel|Group|Mass %|Predicted win %|Actual win %|Full skill|Final skill|Rescue %|Lost %|Regret|
|---|---|---|---|---|---|---|---|---|---|
|Room|abstain|6.83|0.0|0.0|-35.62|0.00|0.0|11.2|1.16|
|Room|low|9.82|62.6|30.0|-46.76|-6.98|14.1|0.3|9.43|
|Room|middle|7.12|65.6|34.0|-30.20|-10.11|8.2|0.4|16.44|
|Room|high|4.26|69.4|61.2|-12.87|-3.47|7.3|0.1|11.70|
|Room|highest|71.97|88.9|95.2|48.39|48.74|0.3|0.0|5.20|
|Air|abstain|5.97|0.0|0.0|-2.93|0.00|0.0|51.0|5.22|
|Air|low|11.64|60.9|58.1|-1.07|0.57|10.4|4.3|6.12|
|Air|middle|11.67|63.8|63.1|2.04|2.60|7.1|1.2|6.83|
|Air|high|14.23|69.0|66.6|8.97|7.39|5.0|0.4|8.89|
|Air|highest|56.47|81.1|80.8|49.77|49.01|2.9|0.1|4.41|
|Piv|abstain|39.06|0.0|0.0|-0.16|0.00|0.0|49.8|0.60|
|Piv|low|23.61|59.0|52.5|-0.15|0.06|13.6|9.1|1.40|
|Piv|middle|15.25|62.5|50.8|-1.63|-0.08|7.0|0.5|3.26|
|Piv|high|13.40|67.6|44.0|-4.06|-1.06|4.0|1.1|6.51|
|Piv|highest|8.67|74.0|41.3|-14.43|-6.26|3.9|0.6|14.43|
|Benard10000|abstain|2.21|0.0|0.0|0.15|0.00|0.0|47.2|1.00|
|Benard10000|low|3.50|61.1|69.5|2.30|0.39|13.9|5.1|2.86|
|Benard10000|middle|6.04|64.7|84.3|7.95|3.62|12.8|2.7|5.44|
|Benard10000|high|9.58|67.8|90.7|16.61|11.36|12.9|0.1|7.20|
|Benard10000|highest|78.67|80.7|93.8|63.35|59.95|1.1|0.0|4.66|
|Benard100000|abstain|18.75|0.0|0.0|-1.60|0.00|0.0|41.4|2.54|
|Benard100000|low|14.67|60.2|53.9|-0.85|0.34|12.8|2.3|4.42|
|Benard100000|middle|14.14|63.4|61.8|2.09|1.72|9.2|1.2|6.43|
|Benard100000|high|12.98|67.6|71.5|11.82|8.00|6.3|0.5|7.79|
|Benard100000|highest|39.47|79.3|81.9|43.92|42.24|1.8|0.1|4.76|
|Benard1000000|abstain|23.72|0.0|0.0|-2.21|0.00|0.0|38.5|2.35|
|Benard1000000|low|14.61|59.7|54.5|-1.69|0.12|13.5|3.7|3.17|
|Benard1000000|middle|13.46|63.0|58.1|0.49|0.99|9.2|1.0|3.51|
|Benard1000000|high|15.05|68.0|60.6|4.45|3.68|7.0|0.7|5.19|
|Benard1000000|highest|33.15|78.1|63.3|11.92|11.73|2.7|0.2|10.35|
|Mantle|abstain|17.22|0.0|0.0|-5.12|0.00|0.0|27.4|1.57|
|Mantle|low|9.72|61.7|40.0|-5.15|-0.38|20.0|5.7|1.09|
|Mantle|middle|19.17|64.8|46.4|-6.38|-1.64|11.6|0.0|2.87|
|Mantle|high|19.17|69.0|40.6|-5.96|-2.09|10.1|0.0|3.38|
|Mantle|highest|34.72|76.8|12.8|-38.62|-27.03|3.2|0.0|27.77|

### Exterior versus interior

For Level and Change, exterior gain compares the withheld edge residual with its reference. For Packet and Moving it compares the exterior fit deficit after refinement to the grid deficit. Outside win is a strict improvement in that exterior criterion. Mismatch is its intersection with failure to beat Hold in the center, as a percentage of all examples. Upper half uses the preregistered exterior statistic, including fractional ties.

|Panel|Method|Exterior gain|Outside win %|Mismatch %|Reference skill|Interior skill|Lower|Upper|
|---|---|---|---|---|---|---|---|---|
|Room|Level|59.55|92.0|33.6|-32.60|-43.67|-52.51|-32.40|
|Room|Change|51.79|81.8|23.5|-21.16|-35.22|-44.94|-23.88|
|Room|Packet|70.37|100.0|31.8|-2.87|18.68|-2.74|49.23|
|Room|Moving|71.15|100.0|33.2|-34.61|-6.59|-26.69|47.65|
|Air|Level|69.13|91.5|47.0|1.28|-1.79|-3.81|0.83|
|Air|Change|61.85|88.5|44.3|-1.52|-5.00|-7.19|-2.03|
|Air|Packet|41.92|100.0|38.6|16.37|29.83|3.47|44.09|
|Air|Moving|50.86|100.0|53.0|-16.68|-0.56|-33.62|20.92|
|Piv|Level|59.93|95.1|62.0|-6.13|-8.09|-8.89|-7.24|
|Piv|Change|20.39|69.6|39.8|-2.41|-3.47|-3.89|-3.06|
|Piv|Packet|36.22|100.0|62.4|-7.73|-7.04|-4.34|-10.62|
|Piv|Moving|17.08|100.0|73.7|-10.04|-13.77|-9.08|-18.41|
|Benard10000|Level|99.81|100.0|63.3|-10.01|-14.50|-13.34|-16.21|
|Benard10000|Change|94.78|100.0|37.2|18.37|14.03|1.24|27.17|
|Benard10000|Packet|81.14|100.0|89.8|-8360.73|-398.10|-620.38|-160.23|
|Benard10000|Moving|25.50|100.0|39.3|27.19|21.14|3.24|41.95|
|Benard100000|Level|99.11|100.0|68.8|-41.69|-39.96|-55.44|-20.51|
|Benard100000|Change|91.66|100.0|62.2|-14.44|-27.44|-37.67|-18.01|
|Benard100000|Packet|77.97|100.0|68.1|-243.22|-13.04|-30.04|7.55|
|Benard100000|Moving|39.68|100.0|55.1|-9.29|-1.01|-19.87|26.93|
|Benard1000000|Level|97.13|100.0|77.7|-55.92|-63.24|-75.22|-47.44|
|Benard1000000|Change|80.93|98.6|71.2|-25.91|-36.57|-46.86|-25.64|
|Benard1000000|Packet|72.53|100.0|67.8|-144.85|-9.19|-14.22|-3.48|
|Benard1000000|Moving|36.48|100.0|68.7|-25.38|-24.69|-30.33|-16.42|
|Mantle|Level|5.97|62.2|53.3|-36.27|-61.14|-111.70|-24.29|
|Mantle|Change|-5.72|57.8|37.8|-13.34|-40.03|-85.18|-15.89|
|Mantle|Packet|28.49|100.0|77.8|-17.58|-20.92|-41.71|-11.85|
|Mantle|Moving|40.27|100.0|75.6|-20.59|-30.93|-89.09|-10.62|

## Resource account

The 384 shared paths used 32.710 summed fit hours and 32.720 summed hours under the recorded total path timers. The eight prediction jobs used 1.415 summed hours. These figures are not wall time. Each path enters once. Consult [training](report/training.csv), [stages](report/stages.csv) and [inference](report/inference.csv) for the separate timings.

|Model|Parameters|Min steps at 300 s|Max steps at 300 s|Seconds at fixed steps|Peak GiB|
|---|---|---|---|---|---|
|Cone|4016640|60416|63488|154.95 to 162.07|4.441|
|ConeFree|4016640|60416|63488|154.46 to 161.82|4.439|
|ConePure|4016640|60416|62976|155.70 to 162.50|4.439|
|ConeDirect|4601632|53248|55808|175.96 to 184.09|4.442|
|ConeNoJet|4016640|59904|62976|155.47 to 163.14|4.440|
|ConeNoScale|4016640|60416|62976|155.35 to 162.91|4.439|
|ConeNoPhase|4016640|60416|62976|155.65 to 162.78|4.439|
|ConePrior|4016640|59904|62976|155.76 to 163.06|4.439|
|Window|4058192|49664|52224|188.15 to 196.19|4.439|
|WindowFree|4058192|49664|52224|187.76 to 195.98|4.439|
|WindowNoGain|4058192|49664|51712|188.32 to 196.20|4.439|
|Ports|3240848|30208|31232|310.46 to 321.04|4.436|
|PortsDirect|3240848|30720|31744|308.02 to 318.54|4.436|
|PortsNoPhase|3240848|30720|31744|309.52 to 319.82|4.436|
|March|5602998|29696|30208|320.48 to 330.63|4.454|
|Transport|4393076|37376|38912|251.97 to 261.87|4.442|
|Regress|2679600|95744|99840|98.07 to 102.45|4.435|
|SymWide|5153478|59392|62976|156.05 to 164.20|4.445|
|LiftNative|5744070|43008|44544|218.38 to 228.13|4.445|
|PastWideDirect|5138406|59392|62464|156.93 to 165.38|4.443|
|Conv|2183198|43520|44032|222.47 to 225.48|4.432|
|Fourier|2249822|58880|59392|165.28 to 165.98|4.432|
|DeepONet|4989286|122368|122880|79.76 to 80.30|4.442|
|Attention|2124190|24064|24576|396.57 to 400.15|4.431|
|Chart|3683845|53248|55296|177.38 to 183.52|4.437|
|ChartDirect|3683845|49664|51200|190.36 to 196.72|4.437|
|Flight|3296162|56832|59392|165.39 to 171.93|4.436|
|Branch|2909504|54784|56832|172.97 to 178.92|4.434|
|Aperture|4785800|45056|47616|205.38 to 216.68|4.441|
|Inward|3974505|27136|27648|350.16 to 358.57|4.437|
|TravelTrim|2456608|86016|89088|110.05 to 114.23|4.433|
|TravelBig|4192928|70144|73728|133.03 to 139.71|4.438|
|JetTime|2456608|86528|89600|109.71 to 113.67|4.432|
|NoVector|2456608|86528|89600|109.75 to 113.83|4.432|
|FlowJet|2752288|77312|79872|122.64 to 127.04|4.433|
|Cues|2410144|92160|95744|102.60 to 106.45|4.432|
|DispDirect|2753442|58368|59392|165.08 to 168.52|4.433|
|RelayNative|2772692|62464|64000|153.13 to 157.42|4.433|
|ShellDirect|2456608|84992|88064|111.46 to 115.26|4.432|
|FloorAux|2515898|72704|74240|132.52 to 135.26|4.432|
|ControlWide|5542665|49664|51712|189.43 to 197.21|4.444|
|Anchor|3185385|55296|55808|175.47 to 177.84|4.436|
|DynamicCouple|5688774|44544|46592|210.75 to 220.22|4.444|
|NoStatic|3555785|28672|28672|336.88 to 342.57|4.437|
|Intense|2983494|75264|77824|125.95 to 130.41|4.434|
|Recurrent|1309894|94208|94720|103.49 to 104.43|4.428|
|Cross|133255|31744|32768|298.55 to 306.68|4.423|
|SymMetric|2983494|74240|77312|127.23 to 131.59|4.435|
