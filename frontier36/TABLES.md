# H36 prospective results for Chart.Margin

[Decision](DECISION.md) · [Scoring](SCORING.md) · [Verified return](return.json) · [Tables](report/) · [Reproduction](../frontier36/tables.py)

**Primary transfer criterion failed.** The required rows are Smoke, Tracer, Buoyancy, transfer. Every one must beat matched and practical at both training budgets, with eight positive seed gains and a positive lower bound. Current adds new models and ablations. All includes even perturbed inputs.

Each query uses 75 exterior reports through frame 4. Error is the spatial RMS of the center 4 by 4 increment from frame 5 to 6, averaged over queries and seeds. Skill measures percent error reduction against Hold. Gains measure percent error reduction against the named comparator. Positive favors the row's primary. Compounds use the registered weighted mean of panel risks normalized by Hold. Each pool reselects the best comparator by panel, fitted seed and paired draw. Bracketed ranges give pointwise 95% intervals from 10,000 paired draws. Descriptive panels have no such intervals. NA denotes unavailable values. Very small values may round to signed zero.

Matched contains 28 readers with the same decision rule. Practical contains 304 controls including Hold. Current has 548. Versions often share weights. The two clocks use checkpoints of the same training path. Comparisons with different prediction runtimes do not establish equal total computation.

Transfer gives Smoke half the weight and each TIDE configuration one quarter. The paired TIDE starts represent related trials. Pressure and across are diagnostics. Star, CBL, Mesh and Nek do not support population intervals.

|Pool|Stable primary rows|Stable replicated panels|Stable replicated panel names|
|---|---|---|---|
|hold|0/4|3/6|Wave-Layer, Wave-Gauss, Room|
|trace|4/4|6/6|Wave-Layer, Wave-Gauss, Smoke, Tracer, Buoyancy, Room|
|neural|0/4|3/6|Wave-Layer, Wave-Gauss, Room|
|matched|0/4|0/6|None|
|practical|0/4|0/6|None|
|current|0/4|0/6|None|
|all|0/4|0/6|None|

The neural row compares the full primary with Free.Margin, which omits the neural input. The first count includes the required summaries. Neither count is a count of independent PDEs.

## 300 training seconds

|Panel|Skill|vs Trace|vs AKR|vs no network|vs matched|vs practical|vs current|
|---|---|---|---|---|---|---|---|
|Smoke|-7.27|34.97 [29.77, 40.39]|-6.72 [-9.28, -4.47]|-1.21 [-2.77, 0.16]|-1.59 [-3.41, -0.53]|-7.27 [-9.91, -4.91]|-7.27 [-9.91, -4.91]|
|Tracer|-1.62|8.95 [4.13, 14.15]|-1.65 [-2.66, -0.66]|-1.32 [-2.42, -0.14]|-1.04 [-2.20, -0.65]|-1.98 [-3.49, -1.40]|-1.98 [-3.49, -1.44]|
|Buoyancy|-2.90|15.62 [10.30, 21.77]|-2.86 [-4.59, -1.34]|-1.67 [-3.03, -0.30]|-1.79 [-3.48, -0.96]|-2.99 [-5.07, -1.83]|-2.99 [-5.07, -1.84]|
|transfer|-4.77|25.63 [21.98, 29.59]|-4.49 [-5.88, -3.27]|-1.35 [-2.27, -0.50]|-1.50 [-2.66, -1.00]|-4.88 [-6.47, -3.75]|-4.88 [-6.47, -3.76]|
|Wave-Layer|20.36|38.40 [34.03, 42.68]|19.70 [16.71, 22.67]|16.57 [13.71, 19.42]|-1.22 [-2.83, -0.01]|-2.27 [-4.13, -0.84]|-2.44 [-4.52, -1.26]|
|Wave-Gauss|27.33|60.83 [55.78, 65.68]|26.46 [23.06, 29.98]|18.14 [15.02, 21.24]|-2.92 [-5.23, -1.43]|-3.94 [-6.51, -2.30]|-4.18 [-6.90, -2.97]|
|Star|0.42|2.74|1.00|-0.16|-0.17|-0.43|-0.45|
|CBL|-0.06|7.84|-0.25|0.02|-0.06|-1.39|-1.39|
|Room|26.50|70.76 [67.36, 73.69]|27.39 [22.71, 32.71]|22.43 [18.89, 26.50]|-11.07 [-18.04, -6.45]|-12.72 [-19.43, -8.02]|-12.72 [-20.19, -8.73]|
|Mesh|-1.12|30.67|-1.13|-0.74|-1.03|-1.25|-1.25|
|Nek|-8.77|68.89|-8.72|-1.89|-3.98|-11.40|-11.40|
|tide|-2.26|12.43 [9.11, 16.22]|-2.25 [-3.27, -1.34]|-1.50 [-2.39, -0.57]|-1.41 [-2.52, -1.07]|-2.48 [-4.00, -1.85]|-2.48 [-4.00, -1.89]|
|pressure|23.85|51.62 [47.87, 55.40]|23.07 [20.81, 25.38]|17.33 [15.24, 19.39]|-2.03 [-3.40, -1.19]|-3.06 [-4.64, -2.09]|-3.26 [-5.03, -2.61]|
|across|5.65|46.91 [44.03, 49.54]|6.20 [4.40, 8.11]|6.13 [4.86, 7.45]|-3.83 [-5.61, -2.83]|-6.81 [-8.75, -5.47]|-6.81 [-8.86, -5.61]|

AKR is FullAKR.Native. Each following leader is a point minimizer. Ties can occur, including equivalence to Hold. The seed count and range after cluster omission here use the practical pool. Counts of physical groups describe the inventory and need not represent independent trials.

|Panel|Queries|Groups|Matched leader|Practical leader|Leader skill|Wins of 8|Omit one|
|---|---|---|---|---|---|---|---|
|Wave-Layer|308|308|Transport.Margin|Transport.Model|22.13|0|-2.53 to -2.14|
|Wave-Gauss|308|308|Transport.Margin|Transport.Full|30.08|0|-4.16 to -3.73|
|Smoke|200|8|Attention.Margin|Hold|0.00|0|-8.02 to -6.50|
|Star|108|1|Cross.Margin|Nystrom.Verify|0.85|0|NA|
|Tracer|288|8|Cross.Margin|Nystrom.Hard|0.35|0|-2.55 to -1.73|
|Buoyancy|288|8|Anchor.Margin|Ridge.Identified|0.09|0|-3.46 to -2.56|
|CBL|768|1|Cues.Margin|Localized|1.31|0|NA|
|Room|5120|32|March.Margin|March.Hard|34.79|0|-14.95 to -12.10|
|Mesh|3072|1|Attention.Margin|Ridge.Contrast|0.13|0|NA|
|Nek|160|5|Cross.Margin|NoStatic.Model|2.36|0|NA|

|Summary|Pool|Single best|vs single best|vs panel leaders|Wins of 8 vs panels|Omit one vs panels|
|---|---|---|---|---|---|---|
|transfer|matched|Cross.Margin|-1.41 [-2.22, -0.70]|-1.50 [-2.66, -1.00]|0|-1.62 to -1.34|
|transfer|practical|Hold|-4.77 [-6.17, -3.49]|-4.88 [-6.47, -3.75]|0|-5.25 to -4.50|
|transfer|current|Free.NetOnly|-4.77 [-6.17, -3.49]|-4.88 [-6.47, -3.76]|0|-5.25 to -4.50|
|tide|matched|Anchor.Margin|-1.35 [-2.44, -0.87]|-1.41 [-2.52, -1.07]|0|-1.66 to -1.28|
|tide|practical|Ridge.Model|-2.28 [-3.70, -1.64]|-2.48 [-4.00, -1.85]|0|-2.81 to -2.15|
|tide|current|FullAKR.Replace|-2.31 [-3.70, -1.65]|-2.48 [-4.00, -1.89]|0|-2.81 to -2.16|
|pressure|matched|Transport.Margin|-2.03 [-3.28, -0.99]|-2.03 [-3.40, -1.19]|0|-2.11 to -1.94|
|pressure|practical|Transport.Full|-2.76 [-4.14, -1.59]|-3.06 [-4.64, -2.09]|0|-3.20 to -2.96|
|pressure|current|Aperture.Full|-2.90 [-4.37, -2.05]|-3.26 [-5.03, -2.61]|0|-3.40 to -3.17|
|across|matched|March.Margin|-2.54 [-4.10, -1.26]|-3.83 [-5.61, -2.83]|0|-4.32 to -3.69|
|across|practical|March.Identified|-4.08 [-5.97, -2.91]|-6.81 [-8.75, -5.47]|0|-7.30 to -6.52|
|across|current|March.Identified|-4.08 [-5.97, -2.91]|-6.81 [-8.86, -5.61]|0|-7.30 to -6.52|

### Where the improvement enters

All columns in the next table except the last two give skill against Hold. Native is the direct field. Full adds the common local action. The no-network control receives the same final rule as the primary. The next to last comparison uses the strongest reference native reader per panel. The last column gives the gain of the primary over Full. These ratios are not additive.

|Panel|Native|Full|No network|Primary|Native vs best direct|Primary vs Full|
|---|---|---|---|---|---|---|
|Smoke|-15.93|-11.22|-5.99|-7.27|-9.96 [-13.14, -7.85]|3.55 [2.64, 4.57]|
|Tracer|-8.13|-3.22|-0.30|-1.62|-5.77 [-8.15, -4.21]|1.55 [1.10, 2.03]|
|Buoyancy|-11.14|-4.51|-1.21|-2.90|-9.74 [-13.01, -6.81]|1.54 [1.11, 1.98]|
|transfer|-12.78|-7.54|-3.37|-4.77|-8.87 [-10.89, -7.54]|2.58 [2.07, 3.16]|
|Wave-Layer|19.24|20.59|4.55|20.36|-1.97 [-4.33, -0.46]|-0.29 [-0.84, 0.23]|
|Wave-Gauss|27.32|27.94|11.22|27.33|-3.34 [-6.35, -1.66]|-0.85 [-1.44, -0.27]|
|Star|-3.37|-0.29|0.58|0.42|-3.02|0.71|
|CBL|-3.07|-0.57|-0.08|-0.06|-2.78|0.51|
|Room|26.40|24.54|5.24|26.50|-10.09 [-17.22, -5.15]|2.59 [2.11, 3.12]|
|Mesh|-9.91|-2.43|-0.38|-1.12|-9.74|1.28|
|Nek|-22.41|-10.43|-6.76|-8.77|-17.39|1.50|
|tide|-9.63|-3.87|-0.75|-2.26|-7.75 [-9.69, -6.35]|1.55 [1.24, 1.86]|
|pressure|23.28|24.27|7.88|23.85|-2.62 [-4.60, -1.63]|-0.56 [-0.95, -0.18]|
|across|0.28|3.15|-0.50|5.65|-9.17 [-11.40, -7.67]|2.58 [2.18, 3.05]|

### Recovery decisions

Win is a strict improvement on Hold. Act is the fraction of nonzero forecasts. Prob is the predicted chance of a win. Skill uses the ratio of pooled means. Top half uses the registered selection separately per seed. Brier, ECE and AUC average within-seed scores, weighted by row count. A nonempty seed with undefined AUC makes that average unavailable.

|Panel|Subset|Act %|Prob %|Win %|Brier|ECE|AUC|Skill|Top half skill|
|---|---|---|---|---|---|---|---|---|---|
|Wave-Layer|all|100.0|84.2|76.2|0.192|0.088|0.447|20.36|22.84|
|Wave-Layer|active|100.0|84.2|76.2|0.192|0.088|0.447|20.36|22.84|
|Wave-Gauss|all|100.0|86.1|79.4|0.169|0.079|0.530|27.33|32.59|
|Wave-Gauss|active|100.0|86.1|79.4|0.169|0.079|0.530|27.33|32.59|
|Smoke|all|90.9|53.7|33.2|0.269|0.212|0.471|-7.27|-13.98|
|Smoke|active|100.0|59.1|36.6|0.295|0.233|0.389|-8.07|-15.19|
|Star|all|69.3|39.4|34.5|0.176|0.074|0.742|0.42|1.01|
|Star|active|100.0|56.8|49.7|0.254|0.107|0.516|0.67|1.53|
|Tracer|all|72.7|46.2|30.8|0.221|0.160|0.683|-1.62|-2.61|
|Tracer|active|100.0|63.5|42.3|0.304|0.220|0.476|-2.11|-2.97|
|Buoyancy|all|78.8|50.2|33.9|0.238|0.168|0.636|-2.90|-5.53|
|Buoyancy|active|100.0|63.7|43.0|0.301|0.213|0.465|-3.59|-6.99|
|CBL|all|40.6|23.2|20.3|0.104|0.032|0.877|-0.06|-0.12|
|CBL|active|100.0|57.2|50.0|0.257|0.078|0.519|-0.14|-0.22|
|Room|all|99.7|77.0|69.8|0.170|0.111|0.839|26.50|53.59|
|Room|active|100.0|77.2|70.0|0.171|0.111|0.838|26.55|53.63|
|Mesh|all|98.5|58.9|45.4|0.269|0.136|0.484|-1.12|-1.90|
|Mesh|active|100.0|59.8|46.1|0.274|0.138|0.469|-1.13|-1.92|
|Nek|all|99.8|64.5|44.4|0.293|0.206|0.492|-8.77|-20.74|
|Nek|active|100.0|64.7|44.5|0.293|0.206|0.490|-8.79|-20.84|

## 32,768 updates

|Panel|Skill|vs Trace|vs AKR|vs no network|vs matched|vs practical|vs current|
|---|---|---|---|---|---|---|---|
|Smoke|-6.53|35.42 [30.17, 40.93]|-5.99 [-8.52, -3.79]|-0.51 [-1.80, 0.65]|-1.02 [-2.72, -0.11]|-6.53 [-9.13, -4.27]|-6.53 [-9.13, -4.27]|
|Tracer|-1.37|9.17 [4.25, 14.40]|-1.40 [-2.41, -0.34]|-1.08 [-2.19, 0.21]|-0.86 [-1.90, -0.66]|-1.73 [-3.20, -1.23]|-1.73 [-3.20, -1.26]|
|Buoyancy|-2.43|16.00 [10.52, 22.37]|-2.39 [-3.94, -1.08]|-1.21 [-2.57, 0.15]|-1.63 [-2.99, -0.82]|-2.52 [-4.49, -1.53]|-2.52 [-4.49, -1.56]|
|transfer|-4.22|26.02 [22.33, 30.05]|-3.95 [-5.29, -2.78]|-0.82 [-1.62, -0.05]|-1.13 [-2.18, -0.69]|-4.33 [-5.87, -3.27]|-4.33 [-5.87, -3.28]|
|Wave-Layer|21.33|39.15 [34.82, 43.42]|20.68 [17.67, 23.64]|17.59 [14.69, 20.45]|-0.61 [-2.20, 0.17]|-1.57 [-3.41, -0.56]|-1.57 [-3.48, -0.86]|
|Wave-Gauss|28.11|61.25 [56.25, 66.01]|27.25 [23.80, 30.78]|19.03 [15.84, 22.17]|-2.16 [-4.62, -0.96]|-3.14 [-5.66, -1.75]|-3.53 [-6.08, -2.46]|
|Star|0.37|2.68|0.94|-0.21|-0.33|-0.49|-0.51|
|CBL|-0.04|7.86|-0.23|0.04|-0.04|-1.37|-1.37|
|Room|27.92|71.32 [67.92, 74.26]|28.80 [23.99, 34.24]|23.94 [20.14, 28.22]|-10.69 [-17.27, -6.17]|-11.80 [-18.43, -7.53]|-11.80 [-18.88, -8.17]|
|Mesh|-1.00|30.76|-1.01|-0.62|-0.91|-1.12|-1.13|
|Nek|-9.19|68.77|-9.14|-2.28|-4.80|-11.43|-11.43|
|tide|-1.90|12.74 [9.35, 16.63]|-1.90 [-2.89, -1.01]|-1.14 [-2.11, -0.08]|-1.24 [-2.18, -0.88]|-2.13 [-3.59, -1.54]|-2.13 [-3.59, -1.58]|
|pressure|24.72|52.18 [48.47, 55.91]|23.96 [21.66, 26.28]|18.28 [16.14, 20.41]|-1.35 [-2.92, -0.73]|-2.31 [-3.98, -1.56]|-2.49 [-4.25, -2.01]|
|across|6.49|47.38 [44.51, 50.04]|7.04 [5.21, 8.97]|6.96 [5.66, 8.33]|-3.42 [-5.04, -2.48]|-6.15 [-8.02, -4.93]|-6.15 [-8.13, -5.07]|

AKR is FullAKR.Native. Each following leader is a point minimizer. Ties can occur, including equivalence to Hold. The seed count and range after cluster omission here use the practical pool. Counts of physical groups describe the inventory and need not represent independent trials.

|Panel|Queries|Groups|Matched leader|Practical leader|Leader skill|Wins of 8|Omit one|
|---|---|---|---|---|---|---|---|
|Wave-Layer|308|308|RelayNative.Margin|Transport.Model|22.55|0|-1.85 to -1.46|
|Wave-Gauss|308|308|Transport.Margin|Transport.Full|30.30|0|-3.28 to -2.98|
|Smoke|200|8|Attention.Margin|Hold|0.00|0|-7.22 to -5.68|
|Star|108|1|DeepONet.Margin|Nystrom.Verify|0.85|0|NA|
|Tracer|288|8|TravelTrim.Margin|Nystrom.Hard|0.35|0|-2.36 to -1.52|
|Buoyancy|288|8|Anchor.Margin|Ridge.Identified|0.09|0|-2.94 to -2.13|
|CBL|768|1|TravelBig.Margin|Localized|1.31|0|NA|
|Room|5120|32|ShellDirect.Margin|ShellDirect.Hard|35.53|0|-13.16 to -11.23|
|Mesh|3072|1|Conv.Margin|Ridge.Contrast|0.13|0|NA|
|Nek|160|5|NoVector.Margin|NoStatic.Model|2.02|0|NA|

|Summary|Pool|Single best|vs single best|vs panel leaders|Wins of 8 vs panels|Omit one vs panels|
|---|---|---|---|---|---|---|
|transfer|matched|Cross.Margin|-0.88 [-1.55, -0.24]|-1.13 [-2.18, -0.69]|0|-1.24 to -1.01|
|transfer|practical|Hold|-4.22 [-5.58, -3.00]|-4.33 [-5.87, -3.27]|0|-4.68 to -3.90|
|transfer|current|Free.NetOnly|-4.22 [-5.58, -3.00]|-4.33 [-5.87, -3.28]|0|-4.68 to -3.90|
|tide|matched|Anchor.Margin|-1.24 [-2.05, -0.69]|-1.24 [-2.18, -0.88]|0|-1.48 to -1.04|
|tide|practical|Ridge.Model|-1.92 [-3.31, -1.34]|-2.13 [-3.59, -1.54]|0|-2.46 to -1.84|
|tide|current|FullAKR.Replace|-1.95 [-3.31, -1.35]|-2.13 [-3.59, -1.58]|0|-2.46 to -1.84|
|pressure|matched|Transport.Margin|-1.33 [-2.69, -0.46]|-1.35 [-2.92, -0.73]|0|-1.42 to -1.28|
|pressure|practical|Transport.Full|-1.99 [-3.43, -1.02]|-2.31 [-3.98, -1.56]|0|-2.46 to -2.24|
|pressure|current|Aperture.Full|-2.19 [-3.64, -1.46]|-2.49 [-4.25, -2.01]|0|-2.65 to -2.42|
|across|matched|DispDirect.Margin|-1.93 [-3.53, -0.92]|-3.42 [-5.04, -2.48]|0|-3.73 to -3.28|
|across|practical|March.Identified|-3.34 [-5.23, -2.43]|-6.15 [-8.02, -4.93]|0|-6.46 to -5.83|
|across|current|March.Identified|-3.34 [-5.23, -2.43]|-6.15 [-8.13, -5.07]|0|-6.46 to -5.83|

### Where the improvement enters

All columns in the next table except the last two give skill against Hold. Native is the direct field. Full adds the common local action. The no-network control receives the same final rule as the primary. The next to last comparison uses the strongest reference native reader per panel. The last column gives the gain of the primary over Full. These ratios are not additive.

|Panel|Native|Full|No network|Primary|Native vs best direct|Primary vs Full|
|---|---|---|---|---|---|---|
|Smoke|-11.72|-9.79|-5.99|-6.53|-5.94 [-8.41, -4.25]|2.97 [2.14, 3.96]|
|Tracer|-5.44|-2.70|-0.30|-1.37|-4.03 [-5.72, -2.66]|1.29 [0.84, 1.82]|
|Buoyancy|-7.82|-3.72|-1.21|-2.43|-6.48 [-9.35, -4.62]|1.24 [0.91, 1.60]|
|transfer|-9.18|-6.50|-3.37|-4.22|-5.60 [-7.21, -4.53]|2.14 [1.69, 2.69]|
|Wave-Layer|20.79|21.61|4.55|21.33|-0.86 [-2.97, 0.07]|-0.35 [-0.84, 0.12]|
|Wave-Gauss|28.34|28.65|11.22|28.11|-2.35 [-5.08, -0.91]|-0.75 [-1.25, -0.23]|
|Star|-2.08|-0.45|0.58|0.37|-1.63|0.81|
|CBL|-1.83|-0.47|-0.08|-0.04|-1.69|0.43|
|Room|28.39|26.12|5.24|27.92|-9.06 [-15.85, -4.70]|2.44 [2.01, 2.95]|
|Mesh|-6.63|-2.09|-0.38|-1.00|-6.40|1.08|
|Nek|-21.09|-11.40|-6.76|-9.19|-16.04|1.98|
|tide|-6.63|-3.21|-0.75|-1.90|-5.26 [-6.79, -4.17]|1.27 [0.98, 1.60]|
|pressure|24.56|25.13|7.88|24.72|-1.56 [-3.50, -0.81]|-0.54 [-0.89, -0.19]|
|across|3.34|4.37|-0.50|6.49|-6.44 [-8.41, -5.21]|2.22 [1.86, 2.65]|

### Recovery decisions

Win is a strict improvement on Hold. Act is the fraction of nonzero forecasts. Prob is the predicted chance of a win. Skill uses the ratio of pooled means. Top half uses the registered selection separately per seed. Brier, ECE and AUC average within-seed scores, weighted by row count. A nonempty seed with undefined AUC makes that average unavailable.

|Panel|Subset|Act %|Prob %|Win %|Brier|ECE|AUC|Skill|Top half skill|
|---|---|---|---|---|---|---|---|---|---|
|Wave-Layer|all|100.0|84.7|75.7|0.197|0.097|0.441|21.33|23.01|
|Wave-Layer|active|100.0|84.7|75.7|0.197|0.097|0.441|21.33|23.01|
|Wave-Gauss|all|100.0|86.5|79.8|0.167|0.075|0.513|28.11|33.00|
|Wave-Gauss|active|100.0|86.5|79.8|0.167|0.075|0.513|28.11|33.00|
|Smoke|all|93.1|55.2|33.4|0.277|0.225|0.456|-6.53|-12.47|
|Smoke|active|100.0|59.3|35.9|0.298|0.242|0.393|-7.06|-13.25|
|Star|all|68.9|39.1|34.5|0.172|0.062|0.768|0.37|0.89|
|Star|active|100.0|56.8|50.1|0.250|0.090|0.559|0.56|1.02|
|Tracer|all|73.1|46.6|31.9|0.220|0.154|0.687|-1.37|-2.31|
|Tracer|active|100.0|63.8|43.7|0.300|0.211|0.482|-1.79|-2.51|
|Buoyancy|all|77.9|49.9|33.9|0.238|0.172|0.635|-2.43|-4.70|
|Buoyancy|active|100.0|64.1|43.5|0.305|0.220|0.451|-3.07|-6.04|
|CBL|all|42.5|24.2|20.6|0.110|0.038|0.868|-0.04|-0.08|
|CBL|active|100.0|56.8|48.4|0.258|0.089|0.521|-0.09|-0.09|
|Room|all|99.7|77.4|70.0|0.169|0.114|0.845|27.92|56.88|
|Room|active|100.0|77.7|70.2|0.170|0.115|0.843|28.05|57.07|
|Mesh|all|98.7|59.3|46.0|0.270|0.135|0.481|-1.00|-1.82|
|Mesh|active|100.0|60.1|46.6|0.273|0.136|0.469|-1.01|-1.83|
|Nek|all|99.8|64.1|45.6|0.293|0.192|0.456|-9.19|-23.51|
|Nek|active|100.0|64.2|45.7|0.293|0.192|0.454|-9.20|-23.58|

## Mechanism checks at 300 training seconds

The full [paired](report/paired.csv), [contrast](report/contrasts.csv), [scale](report/projection.csv), [depth](report/depth.csv) and [stratified](report/strata_pool.csv) tables preserve both budgets.

Each cell gives the gain of Chart.Native over a frozen variant. A response to a perturbation alone cannot identify a physical mechanism.

|Panel|Chart.Early|Chart.Impute|Chart.Reflect|
|---|---|---|---|
|Smoke|-2.13 [-3.10, -1.26]|-1.97 [-2.90, -1.12]|0.70 [-0.68, 2.10]|
|Tracer|-1.76 [-2.37, -1.04]|-1.63 [-2.24, -0.92]|0.06 [-0.82, 1.11]|
|Buoyancy|-1.89 [-2.77, -1.06]|-1.69 [-2.52, -0.91]|0.26 [-0.86, 1.49]|
|transfer|-1.98 [-2.60, -1.42]|-1.82 [-2.39, -1.28]|0.44 [-0.40, 1.32]|
|Wave-Layer|0.39 [-0.47, 1.24]|0.45 [-0.39, 1.28]|3.58 [2.08, 5.06]|
|Wave-Gauss|1.37 [0.13, 2.63]|1.46 [0.22, 2.69]|7.02 [4.95, 9.15]|
|Star|-0.68|-0.67|0.29|
|CBL|-2.69|-2.65|0.66|
|Room|0.94 [0.01, 2.01]|1.48 [0.54, 2.59]|5.77 [4.17, 7.66]|
|Mesh|-1.11|-1.03|0.45|
|Nek|-0.23|-0.34|-0.31|
|tide|-1.83 [-2.40, -1.21]|-1.66 [-2.22, -1.09]|0.16 [-0.67, 1.02]|
|pressure|0.85 [0.11, 1.62]|0.93 [0.20, 1.66]|5.24 [3.98, 6.50]|
|across|-1.25 [-1.75, -0.76]|-0.99 [-1.47, -0.53]|1.80 [1.06, 2.60]|

The next rows apply the same procedure to Flight.Native.

|Panel|Flight.Flip|Flight.Delay|Flight.Advance|
|---|---|---|---|
|Smoke|-10.57 [-13.16, -8.11]|-4.11 [-5.38, -2.79]|-1.56 [-2.32, -0.77]|
|Tracer|-3.83 [-5.70, -1.61]|-3.31 [-4.24, -2.53]|0.10 [-0.19, 0.44]|
|Buoyancy|-8.42 [-10.64, -6.38]|-5.08 [-6.28, -3.92]|-0.52 [-1.14, 0.13]|
|transfer|-8.38 [-9.89, -6.97]|-4.16 [-4.90, -3.45]|-0.90 [-1.31, -0.48]|
|Wave-Layer|27.43 [23.68, 31.22]|-0.08 [-1.51, 1.37]|2.10 [0.94, 3.28]|
|Wave-Gauss|38.56 [34.29, 42.76]|0.52 [-1.33, 2.44]|6.76 [5.02, 8.65]|
|Star|-2.59|-0.91|-0.45|
|CBL|-0.22|0.02|-0.01|
|Room|37.04 [32.09, 42.51]|25.01 [20.47, 30.24]|17.74 [15.05, 21.01]|
|Mesh|-6.77|-5.17|0.00|
|Nek|-13.24|-11.58|-5.48|
|tide|-6.13 [-7.49, -4.70]|-4.21 [-4.89, -3.63]|-0.21 [-0.58, 0.19]|
|pressure|33.14 [30.27, 36.05]|0.20 [-0.95, 1.42]|4.35 [3.32, 5.44]|
|across|8.16 [6.05, 10.36]|5.06 [3.58, 6.65]|4.50 [3.73, 5.35]|

Native depth diagnostics use all four temporal increments for Chart. Temporal scores compare component RMS to zero. Phase scores concern the first harmonic and are unavailable without support. They are distinct from the final increment and from the decision rule.

|Panel|Depth|Skill|DC|First|Nyquist|Coherence|Absolute|Relative|Quadrature|
|---|---|---|---|---|---|---|---|---|---|
|Wave-Layer|1|60.219|63.273|54.560|60.045|0.891|0.893|1.000|NA|
|Wave-Layer|5|26.146|28.741|16.225|20.997|0.549|0.532|0.513|0.444|
|Wave-Gauss|1|56.035|66.614|48.717|41.856|0.862|0.869|1.000|NA|
|Wave-Gauss|5|26.206|28.635|14.904|18.257|0.526|0.537|0.482|0.474|
|Smoke|1|10.940|17.843|13.045|3.760|0.494|0.479|1.000|NA|
|Smoke|5|-5.613|-13.624|-4.285|-2.198|-0.022|-0.005|-0.012|0.008|
|Star|1|16.404|17.642|7.968|7.538|0.392|0.389|1.000|NA|
|Star|5|-2.586|-1.473|-3.778|-5.753|-0.031|0.001|-0.099|-0.046|
|Tracer|1|11.859|13.592|15.622|7.806|0.537|0.436|1.000|NA|
|Tracer|5|-4.176|-2.651|-3.328|-3.696|0.014|0.008|0.009|-0.030|
|Buoyancy|1|13.538|19.883|12.207|6.028|0.485|0.450|1.000|NA|
|Buoyancy|5|-6.545|-5.940|-5.781|-7.555|0.068|0.052|0.075|0.089|
|CBL|1|-1.403|0.448|-0.936|-0.805|0.099|0.080|1.000|NA|
|CBL|5|-2.473|-2.825|-0.929|-1.043|0.003|0.005|0.016|0.019|
|Room|1|41.253|26.906|24.976|16.540|0.672|0.787|1.000|NA|
|Room|5|25.819|12.060|10.326|6.549|0.443|0.582|0.333|0.289|
|Mesh|1|8.252|13.237|10.067|1.536|0.437|0.439|1.000|NA|
|Mesh|5|-5.200|-10.794|-5.290|-3.033|-0.001|-0.001|-0.001|-0.011|
|Nek|1|33.763|16.868|34.431|39.910|0.776|0.756|1.000|NA|
|Nek|5|23.437|-0.568|24.679|31.768|0.725|0.677|0.868|0.278|

Each of four orthogonal field components is assessed on its own. Signed limit fits one scalar with knowledge of each true target. It is a retrospective direction diagnostic, unavailable at inference. Cosines exclude zero support. A high value of the limit for the one-dimensional mean is automatic on nonzero predictions.

|Panel|Component|Native skill|Native cosine|Native signed limit|Full skill|Final skill|Final active %|
|---|---|---|---|---|---|---|---|
|Wave-Layer|mean|34.519|0.706|100.000|36.82|36.03|100.0|
|Wave-Layer|row|14.145|0.312|43.620|15.23|15.25|100.0|
|Wave-Layer|column|13.406|0.346|47.040|13.95|13.90|100.0|
|Wave-Layer|interaction|10.058|0.298|28.650|11.35|11.51|100.0|
|Wave-Gauss|mean|40.870|0.772|100.000|41.93|40.67|100.0|
|Wave-Gauss|row|15.948|0.369|53.535|17.01|16.94|100.0|
|Wave-Gauss|column|14.492|0.411|51.979|16.06|15.99|100.0|
|Wave-Gauss|interaction|9.843|0.287|30.033|9.62|9.62|100.0|
|Smoke|mean|-39.301|-0.033|100.000|-33.51|-23.06|90.9|
|Smoke|row|-10.857|-0.022|35.355|-3.43|-1.30|90.9|
|Smoke|column|-9.085|-0.007|28.871|-6.52|-3.42|90.9|
|Smoke|interaction|-2.771|0.003|11.259|-1.46|-0.90|90.9|
|Star|mean|-5.207|0.083|100.000|1.73|2.43|69.3|
|Star|row|-4.260|0.027|35.398|-2.00|-0.67|69.3|
|Star|column|-2.976|0.017|29.503|-1.21|-0.56|69.3|
|Star|interaction|-1.877|0.002|13.337|-1.18|-0.33|69.3|
|Tracer|mean|-10.493|0.014|100.000|-5.10|-2.65|72.7|
|Tracer|row|-10.788|0.026|30.425|-4.57|-2.08|72.7|
|Tracer|column|-6.716|0.007|30.946|-1.82|-0.38|72.7|
|Tracer|interaction|-5.151|0.006|11.852|-2.07|-1.02|72.7|
|Buoyancy|mean|-10.844|0.037|100.000|-2.16|-0.81|78.8|
|Buoyancy|row|-15.145|0.010|32.405|-8.02|-5.29|78.8|
|Buoyancy|column|-12.647|0.024|33.629|-5.88|-4.10|78.8|
|Buoyancy|interaction|-6.917|-0.011|12.078|-2.95|-1.90|78.8|
|CBL|mean|-9.413|0.060|100.000|-0.70|0.02|40.6|
|CBL|row|-3.231|0.010|23.209|-0.97|-0.13|40.6|
|CBL|column|-1.985|-0.002|24.649|-0.42|-0.02|40.6|
|CBL|interaction|-0.545|0.001|7.084|-0.27|-0.04|40.6|
|Room|mean|28.269|0.589|100.000|25.04|26.94|99.7|
|Room|row|21.633|0.389|56.590|21.76|24.36|99.7|
|Room|column|24.381|0.391|58.343|23.28|25.86|99.7|
|Room|interaction|26.026|0.235|47.229|24.10|26.20|99.7|
|Mesh|mean|-17.133|0.016|100.000|-4.45|-2.11|98.5|
|Mesh|row|-10.897|0.011|31.370|-2.97|-1.29|98.5|
|Mesh|column|-9.625|0.016|31.936|-1.72|-0.80|98.5|
|Mesh|interaction|-3.414|0.004|9.900|-0.73|-0.30|98.5|
|Nek|mean|-20.421|-0.100|100.000|-8.57|-8.20|99.8|
|Nek|row|-55.898|-0.027|45.574|-33.80|-20.88|99.8|
|Nek|column|-55.174|0.034|49.849|-42.67|-22.59|99.8|
|Nek|interaction|-73.328|0.002|20.175|-52.63|-29.81|99.8|

## Resource account

The 384 shared paths used 32.514 summed fit hours and 32.524 summed hours under the recorded total path timers. The eight prediction jobs used 0.729 summed hours. These figures are not wall time. Each path enters once. Consult [training](report/training.csv), [stages](report/stages.csv) and [inference](report/inference.csv) for the separate timings.

|Model|Parameters|Min steps at 300 s|Max steps at 300 s|Seconds at fixed steps|Peak GiB|
|---|---|---|---|---|---|
|Chart|3683845|53248|55296|177.33 to 183.35|3.676|
|ChartPure|3403589|58880|60416|162.03 to 166.18|3.675|
|Flight|3296162|57344|59392|165.16 to 170.19|3.674|
|FlightReverse|3296162|57344|59392|165.21 to 170.42|3.674|
|ChartLoose|3683845|53760|55296|177.46 to 182.42|3.676|
|ChartDirect|3683845|50176|51200|190.25 to 194.73|3.676|
|FlightLoose|3347362|55808|57856|169.87 to 174.90|3.674|
|ChartZero|3403589|58880|59904|163.64 to 166.99|3.675|
|FlightStatic|3296162|57344|59392|165.16 to 170.26|3.674|
|ChartBackward|3683845|53760|55296|177.20 to 182.16|3.676|
|ChartNoFlow|3683845|53760|55296|177.38 to 182.10|3.676|
|ChartNoLag|3683845|53760|55296|177.41 to 182.25|3.676|
|March|5602998|29696|30720|319.30 to 330.20|3.877|
|Transport|4393076|37376|38912|252.03 to 260.26|3.679|
|Regress|2679600|96256|100352|97.85 to 101.76|3.673|
|SymWide|5153478|60416|63488|154.87 to 162.44|3.680|
|LiftNative|5744070|43008|44544|218.46 to 227.68|3.685|
|PastWideDirect|5138406|59392|62976|155.30 to 165.17|3.682|
|Conv|2183198|43520|44032|222.38 to 225.19|3.669|
|Fourier|2249822|58880|59392|165.53 to 165.92|3.670|
|DeepONet|4989286|121344|122880|79.72 to 82.61|3.680|
|Attention|2124190|24064|24576|395.89 to 400.16|3.692|
|Branch|2909504|54784|56832|172.80 to 178.64|3.672|
|BranchFree|2909504|54784|56832|172.27 to 178.61|3.672|
|BranchDirect|4077792|46080|47616|204.36 to 212.27|3.676|
|BranchFlat|2909504|54784|56832|172.41 to 178.67|3.672|
|Aperture|4785800|45568|47616|205.33 to 214.09|3.680|
|ApertureFree|4785800|45568|47616|205.32 to 214.33|3.679|
|ApertureDirect|4785800|46080|47104|206.79 to 213.25|3.679|
|AperturePast|3617512|56320|57856|169.80 to 173.51|3.674|
|TravelTrim|2456608|86528|89088|109.97 to 113.11|3.670|
|TravelBig|4192928|70656|73728|133.26 to 138.25|3.676|
|JetTime|2456608|87040|89600|109.66 to 112.81|3.670|
|NoVector|2456608|87040|89600|109.67 to 112.69|3.670|
|FlowJet|2752288|77824|79872|122.51 to 126.05|3.671|
|Cues|2410144|93184|95744|102.50 to 105.58|3.670|
|DispDirect|2753442|58368|59392|164.86 to 167.21|3.671|
|RelayNative|2772692|62464|64000|152.75 to 156.99|3.671|
|ShellDirect|2456608|84992|88064|111.53 to 115.22|3.670|
|FloorAux|2515898|72704|74240|132.35 to 134.88|3.670|
|ControlWide|5542665|49664|51712|188.77 to 196.97|3.682|
|Anchor|3185385|55296|55808|175.34 to 177.99|3.674|
|DynamicCouple|5688774|44544|46592|210.66 to 219.67|3.682|
|NoStatic|3555785|28160|29184|336.39 to 343.80|3.675|
|Intense|2983494|75264|77824|126.03 to 129.81|3.672|
|Recurrent|1309894|94208|94720|103.53 to 104.29|3.666|
|Cross|133255|31744|32768|298.60 to 306.07|3.662|
|SymMetric|2983494|74752|77312|127.14 to 130.96|3.673|
