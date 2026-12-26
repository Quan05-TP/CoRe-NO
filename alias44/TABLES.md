# H44 paired comparison

[Protocol](DECISION.md) / [Checks](TEST.md) / [Receipt](return.json) / [Data](report)

One prespecified predictor, **Resolve.Learned**, at 75 measurements. Each risk is the mean spatial RMS error of the signed central change, divided by the corresponding zero-change error. Positive percentages of relative error reduction favor the nominee. Brackets give paired 95% pointwise intervals from 10,000 resamples. Counts give positive paired signs among eight training seeds. Reselection within a control pool occurs for every seed and resample.

## Registered checks

A pass requires all eight gains and the lower confidence limit to be positive at both 32,768 updates and the 270 s training cap. For broad transfer, both systems, each porous plane and the two-system mean must pass. The two planes use the same 12 runs. Both use the same bootstrap weights. The four rooms give very limited evidence about variability across rooms.

* Per-system practical leaders **fail**

* Practical and exact readout replay **fail**

* Porous convection against practical leaders **fail**

* Porous convection and exact readout replay **fail**

|Control pool|Passes on Sound, Center, Boundary, Porous|Combined|All five|
|---|---:|---:|---:|
|practical|0/4|0|no|
|same|0/4|0|no|
|fixed|0/4|0|no|
|adaptive|0/4|0|no|
|study|0/4|0|no|
|trace|4/4|1|yes|
|stack|4/4|1|yes|
|hold|0/4|0|no|
|single|0/4|0|no|
|ablation|0/4|0|no|

## Fixed comparison by panel

Sound is measured. Center and Boundary are simulations at two different heights. Practical compares 177 choices with equal report budgets. Same compares the 13 replays and six alternatives on the nominee's exact observation path.

|Panel|Groups|Risk|Best practical|Gain %|Best same|Gain %|
|---|---:|---:|---:|---:|---:|---:|
|Sound|4|1.01016|Resolve.Mix|-1.91 [-2.84, 0.13] 0/8|Resolve.Mix|-1.91 [-2.79, 0.16] 0/8|
|Center|12|1.14414|Hold|-14.41 [-19.41, -7.94] 0/8|Resolve.Likelihood|-0.40 [-4.25, -0.08] 0/8|
|Boundary|12|1.03368|Hold|-3.37 [-7.99, -0.41] 0/8|Resolve.Likelihood|-0.57 [-2.98, 0.01] 0/8|

## Fixed pooled risks

The per-panel rule takes the mean of different best comparator risks. Common uses the same comparator in every panel. Porous weights planes equally. Combined weights sound and porous equally. Study includes interventions.

|Group|Pool|Risk|Per-panel gain %|Common gain %|Common selection|
|---|---:|---:|---:|---:|---:|
|Porous|practical|1.08891|-8.89 [-13.13, -4.77] 0/8|-8.89 [-13.13, -3.81] 0/8|Hold|
|Porous|same|1.08891|-0.48 [-3.14, -0.24] 0/8|-0.48 [-2.56, -0.14] 0/8|Resolve.Likelihood|
|Porous|study|1.08891|-8.89 [-13.13, -4.83] 0/8|-8.89 [-13.13, -3.81] 0/8|Hold|
|Porous|trace|1.08891|53.69 [48.89, 57.14] 8/8|53.69 [48.89, 57.14] 8/8|Trace|
|Porous|stack|1.08891|99.98 [99.97, 99.98] 8/8|99.98 [99.97, 99.98] 8/8|CenterAKR|
|Porous|hold|1.08891|-8.89 [-13.13, -3.81] 0/8|-8.89 [-13.13, -3.81] 0/8|Hold|
|Porous|single|1.08891|-1.06 [-1.78, -0.51] 0/8|-1.06 [-1.78, -0.39] 0/8|Resolve.1|
|Combined|practical|1.04953|-5.41 [-7.57, -3.15] 0/8|-4.95 [-7.23, -2.06] 0/8|Hold|
|Combined|same|1.04953|-1.16 [-2.58, -0.32] 0/8|0.34 [-2.19, 0.70] 7/8|Resolve.Spectrum|
|Combined|study|1.04953|-6.00 [-8.18, -3.81] 0/8|-4.95 [-7.23, -2.06] 0/8|Hold|
|Combined|trace|1.04953|42.09 [37.76, 45.37] 8/8|42.09 [37.76, 45.37] 8/8|Trace|
|Combined|stack|1.04953|99.99 [99.98, 99.99] 8/8|99.99 [99.98, 99.99] 8/8|CenterAKR|
|Combined|hold|1.04953|-4.95 [-7.23, -2.06] 0/8|-4.95 [-7.23, -2.06] 0/8|Hold|
|Combined|single|1.04953|-0.73 [-1.17, -0.41] 0/8|-0.51 [-0.95, -0.20] 0/8|Resolve.1|

## Fixed direct contrasts

Percent error reductions against each control. Single allows one fixed program out of four using the same weights. Coupling is the H43 nominee. Trace and the better of two adaptive kernel regressors (AKR) use fixed reports.

|Panel|Hold|Trace|Best AKR|Best fixed program|Coupling|DensePolicy|NoLong|
|---|---:|---:|---:|---:|---:|---:|---:|
|Sound|-1.02|20.67|99.99|-0.39|2.03|2.15|1.82|
|Center|-14.41|45.18|99.97|-1.33|4.73|4.66|5.11|
|Boundary|-3.37|60.47|99.98|-0.75|7.33|6.84|7.18|
|Porous|-8.89|53.69|99.98|-1.06|5.98|5.71|6.10|
|Combined|-4.95|42.09|99.99|-0.73|4.12|4.03|4.09|

## Fixed interventions

Paired gain with pointwise intervals. NoAdjust removes the conditional design correction. Within removes the between-hypothesis covariance. Known treats dynamics as if revealed. Those changes can alter the acquired values. All later changes hold the entire observation path fixed. A component can contribute without the full predictor surpassing competing methods.

|Intervention|Sound|Center|Boundary|Porous|Combined|
|---|---:|---:|---:|---:|---:|
|NoAdjust|0.00 [-0.00, 0.01] 5/8|-0.00 [-0.00, 0.00] 3/8|0.02 [-0.02, 0.06] 7/8|0.01 [-0.01, 0.03] 7/8|0.01 [-0.00, 0.02] 8/8|
|Within|0.00 [-0.01, 0.01] 3/8|-0.00 [-0.00, 0.00] 3/8|-0.01 [-0.05, 0.02] 2/8|-0.00 [-0.02, 0.01] 2/8|-0.00 [-0.01, 0.01] 4/8|
|Known|0.00 [-0.01, 0.01] 3/8|-0.00 [-0.00, 0.00] 3/8|-0.02 [-0.07, 0.03] 2/8|-0.01 [-0.03, 0.01] 2/8|-0.00 [-0.02, 0.01] 4/8|
|Raw|2.09 [1.42, 2.61] 8/8|5.40 [2.55, 7.36] 8/8|7.65 [5.45, 9.11] 8/8|6.48 [4.45, 7.96] 8/8|4.42 [3.25, 5.29] 8/8|
|Likelihood|1.59 [0.85, 2.18] 8/8|-0.40 [-1.29, 0.09] 0/8|-0.57 [-1.38, 0.14] 0/8|-0.48 [-1.02, -0.04] 0/8|0.53 [0.07, 0.90] 8/8|
|Censor|-0.09 [-0.29, 0.13] 1/8|-0.66 [-1.21, -0.07] 0/8|-1.09 [-1.70, -0.41] 0/8|-0.86 [-1.30, -0.36] 0/8|-0.49 [-0.75, -0.20] 0/8|
|NoWave|1.55 [0.79, 2.14] 8/8|0.02 [-0.01, 0.05] 8/8|-0.64 [-1.39, -0.01] 0/8|-0.29 [-0.66, 0.01] 0/8|0.60 [0.20, 0.94] 8/8|
|NoFlow|0.03 [0.02, 0.08] 8/8|-0.42 [-1.30, 0.05] 0/8|0.05 [-0.11, 0.22] 7/8|-0.20 [-0.66, 0.08] 0/8|-0.09 [-0.32, 0.06] 0/8|
|NegPhase|0.37 [0.07, 0.74] 8/8|-0.03 [-0.07, 0.05] 0/8|0.53 [-0.47, 1.82] 8/8|0.24 [-0.24, 0.84] 8/8|0.30 [-0.01, 0.65] 8/8|
|Free|0.40 [0.30, 0.51] 8/8|5.58 [3.37, 7.17] 8/8|7.87 [5.45, 9.46] 8/8|6.68 [4.85, 8.01] 8/8|3.76 [2.71, 4.54] 8/8|
|OnlyWave|-1.69 [-2.62, 0.82] 0/8|51.71 [40.39, 61.84] 8/8|22.27 [17.37, 28.23] 8/8|41.13 [33.59, 48.92] 8/8|26.17 [20.49, 32.68] 8/8|
|Spectrum|-1.74 [-2.64, 0.42] 0/8|2.81 [-4.25, 11.08] 8/8|1.52 [-1.85, 5.48] 8/8|2.20 [-2.56, 7.35] 8/8|0.34 [-2.19, 3.33] 8/8|
|Sweeping|-0.36 [-1.94, 1.57] 0/8|3.65 [-1.62, 10.24] 8/8|-0.08 [-2.98, 3.57] 3/8|1.92 [-1.78, 6.19] 8/8|0.83 [-1.26, 3.37] 8/8|
|Mix|-1.91 [-2.79, 0.16] 0/8|3.65 [-1.66, 10.27] 8/8|2.19 [-0.72, 5.62] 8/8|2.96 [-0.84, 7.03] 8/8|0.68 [-1.34, 3.13] 8/8|
|Calm|-0.11 [-0.19, -0.07] 0/8|-0.27 [-0.49, -0.02] 0/8|-0.59 [-0.83, -0.30] 0/8|-0.42 [-0.58, -0.22] 0/8|-0.27 [-0.37, -0.16] 0/8|
|Allow|-0.05 [-0.16, 0.05] 1/8|-0.39 [-0.67, -0.06] 0/8|-0.77 [-1.20, -0.32] 0/8|-0.57 [-0.81, -0.29] 0/8|-0.32 [-0.46, -0.16] 0/8|
|Close|-0.02 [-0.34, 0.39] 3/8|-0.83 [-1.61, -0.03] 0/8|-1.29 [-2.14, -0.20] 0/8|-1.05 [-1.68, -0.31] 0/8|-0.55 [-0.94, -0.11] 0/8|
|Resonant|-2.56 [-3.33, -1.39] 0/8|-0.69 [-1.28, -0.08] 0/8|-0.67 [-1.46, 0.20] 0/8|-0.68 [-1.25, -0.09] 0/8|-1.58 [-2.05, -0.95] 0/8|
|Reverberant|-2.60 [-3.41, -1.40] 0/8|-0.68 [-1.29, -0.03] 0/8|-0.07 [-1.11, 1.21] 2/8|-0.39 [-1.07, 0.36] 0/8|-1.44 [-1.96, -0.74] 0/8|
|BalancedMix|-2.51 [-3.35, -1.26] 0/8|-0.01 [-0.05, 0.04] 1/8|-0.36 [-0.67, -0.05] 0/8|-0.18 [-0.32, -0.04] 0/8|-1.28 [-1.69, -0.69] 0/8|
|HighBand|-3.06 [-4.15, -1.41] 0/8|-0.31 [-0.56, -0.03] 0/8|-0.04 [-0.57, 0.60] 3/8|-0.18 [-0.51, 0.18] 0/8|-1.54 [-2.08, -0.73] 0/8|
|Amplify|-2.36 [-3.08, -1.30] 0/8|-0.76 [-1.55, 0.05] 0/8|0.24 [-1.06, 1.77] 8/8|-0.28 [-1.13, 0.65] 0/8|-1.27 [-1.83, -0.56] 0/8|

## Fixed whole rooms and runs

The competitors in each row were selected by the overall panel risk. The last column reselects the best practical competitor on the remaining rooms or runs after omitting this row. None of these are extra test systems.

|Panel|Unit|Windows|Risk|vs Hold %|vs practical %|vs same %|Omit gain %|
|---|---:|---:|---:|---:|---:|---:|---:|
|Sound|Room B|1536|1.02714|-2.71|-3.19|-3.19|-1.48|
|Sound|VR Lab|1536|0.94775|5.23|3.16|3.16|-2.38|
|Sound|Listening Room|1536|0.99898|0.10|-2.12|-2.12|-1.79|
|Sound|Product Room|1536|1.02672|-2.67|-2.02|-2.02|-1.85|
|Center|C1|256|1.74579|-74.58|-74.58|0.04|-14.35|
|Center|C2|256|0.96595|3.41|3.41|0.06|-14.97|
|Center|C3|256|1.19705|-19.71|-19.71|0.40|-12.61|
|Center|C4|256|1.26098|-26.10|-26.10|-0.30|-12.41|
|Center|C5|256|1.09810|-9.81|-9.81|-0.79|-14.99|
|Center|C6|256|1.09802|-9.80|-9.80|0.14|-15.09|
|Center|C7|256|1.27314|-27.31|-27.31|-6.03|-13.94|
|Center|C8|256|1.14388|-14.39|-14.39|-0.18|-14.42|
|Center|C9|256|1.04580|-4.58|-4.58|0.03|-15.39|
|Center|C10|256|1.04863|-4.86|-4.86|-1.00|-15.42|
|Center|C11|256|1.20201|-20.20|-20.20|-1.74|-14.14|
|Center|C14|256|0.39403|60.60|60.60|3.05|-14.82|
|Boundary|C1|256|1.71095|-71.09|-71.09|0.05|-3.36|
|Boundary|C2|256|0.98246|1.75|1.75|-0.01|-3.40|
|Boundary|C3|256|1.15423|-15.42|-15.42|-0.01|-2.22|
|Boundary|C4|256|1.14200|-14.20|-14.20|-1.32|-2.60|
|Boundary|C5|256|1.04563|-4.56|-4.56|-0.70|-3.30|
|Boundary|C6|256|1.04245|-4.24|-4.24|-2.53|-3.26|
|Boundary|C7|256|1.03112|-3.11|-3.11|0.35|-3.39|
|Boundary|C8|256|1.03460|-3.46|-3.46|-0.24|-3.35|
|Boundary|C9|256|1.04298|-4.30|-4.30|0.20|-3.22|
|Boundary|C10|256|1.05265|-5.27|-5.27|-2.38|-3.13|
|Boundary|C11|256|1.03464|-3.46|-3.46|-0.08|-3.36|
|Boundary|C14|256|0.81999|18.00|18.00|1.24|-5.89|

Equal room average skill vs zero change is -0.01%. The registered primary estimate pools absolute errors before division.

## Fixed measurement scales

ISOBEL uses a causal filter (Hz), stored-sample stride and first or last 64 time origins. Porous rows use spatial width in cells and first snapshot number. Here the comparator is selected within each cell for description only. The primary panel comparisons above use no such selection.

|Panel|Hz or width|Stride or start|Half|Windows|Risk|Practical|Gain %|Same gain %|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Sound|320|16|early|512|0.96159|AdaptiveRoot.3|1.12|1.50|
|Sound|320|16|late|512|1.09429|SymWide.Only|-9.48|-9.07|
|Sound|320|32|early|512|0.93387|Witness.3|1.80|1.90|
|Sound|320|32|late|512|1.05198|Resolve.OnlyWave|-8.84|-8.84|
|Sound|320|48|early|512|0.92766|Carry.3|0.68|1.12|
|Sound|320|48|late|512|1.01217|Resolve.OnlyWave|-6.38|-6.38|
|Sound|860|8|early|512|1.03908|TraceJ0|-3.92|-3.57|
|Sound|860|8|late|512|1.04199|Hold|-4.20|-4.16|
|Sound|860|12|early|512|1.03118|Hold|-3.12|-2.32|
|Sound|860|12|late|512|1.04331|Resolve.Mix|-4.36|-4.36|
|Sound|860|16|early|512|1.02753|Hold|-2.75|-2.22|
|Sound|860|16|late|512|1.04870|Resolve.Spectrum|-4.96|-4.96|
|Center|20|1|-|192|1.12798|Hold|-12.80|-1.06|
|Center|20|2|-|192|1.11651|Hold|-11.65|-4.98|
|Center|20|3|-|192|1.04261|Hold|-4.26|-3.81|
|Center|20|4|-|192|1.13198|Hold|-13.20|-2.38|
|Center|40|1|-|192|1.19680|Hold|-19.68|-0.18|
|Center|40|2|-|192|1.10679|Hold|-10.68|-0.54|
|Center|40|3|-|192|1.07609|Hold|-7.61|-2.30|
|Center|40|4|-|192|1.13433|Hold|-13.43|-0.91|
|Center|60|1|-|192|1.22839|Hold|-22.84|-0.53|
|Center|60|2|-|192|1.10346|Hold|-10.35|0.01|
|Center|60|3|-|192|1.10292|Hold|-10.29|-2.05|
|Center|60|4|-|192|1.19019|Hold|-19.02|-0.32|
|Center|80|1|-|192|1.24595|Hold|-24.59|-0.53|
|Center|80|2|-|192|1.12861|Hold|-12.86|-1.88|
|Center|80|3|-|192|1.15362|Hold|-15.36|-0.51|
|Center|80|4|-|192|1.22560|Hold|-22.56|-0.38|
|Boundary|20|1|-|192|1.02851|Hold|-2.85|-1.92|
|Boundary|20|2|-|192|1.03837|Hold|-3.84|-0.67|
|Boundary|20|3|-|192|1.00182|Resolve.Sweeping|-2.41|-2.41|
|Boundary|20|4|-|192|1.03821|Hold|-3.82|-0.47|
|Boundary|40|1|-|192|1.04534|Witness.0|-4.62|-2.31|
|Boundary|40|2|-|192|1.03356|Hold|-3.36|-2.35|
|Boundary|40|3|-|192|1.02136|Hybrid.3|-4.03|-1.93|
|Boundary|40|4|-|192|1.02927|Hold|-2.93|-0.75|
|Boundary|60|1|-|192|1.01059|Witness.3|-1.09|-0.07|
|Boundary|60|2|-|192|1.01025|Hold|-1.03|-0.41|
|Boundary|60|3|-|192|1.03266|Hold|-3.27|-1.15|
|Boundary|60|4|-|192|1.05109|Hold|-5.11|-0.18|
|Boundary|80|1|-|192|1.04034|Hold|-4.03|-1.05|
|Boundary|80|2|-|192|1.04162|Hold|-4.16|-2.23|
|Boundary|80|3|-|192|1.05309|Hold|-5.31|-1.49|
|Boundary|80|4|-|192|1.06533|Hold|-6.53|-2.87|

## Fixed information value

First space is the fraction requesting four normal measurements first. Second space is the fraction buying lateral measurements at the second stage. Switch is the frequency of changing the second choice relative to Open, which cannot react to the four new values. Gains use the ratio of seed mean risks. The last two columns split the gap to the four-way hindsight minimum as percentages of the zero-change error. That minimum is unattainable.

|Panel|First space %|Second space %|Switch %|Gain vs Open %|vs Static %|vs Uniform %|First gap|Second gap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Sound|95.78|51.22|4.67|-0.01|-0.01|0.03|3.02|3.41|
|Center|94.84|44.91|6.23|-0.00|-0.01|-0.74|9.53|7.48|
|Boundary|85.25|39.21|5.97|-0.01|0.02|-0.33|3.79|3.74|

## Fixed confidence and retained cases

The event is a strict win against zero change. The Brier score, ten-bin absolute calibration gap and rank AUC are averaged across seeds. Any seed with constant labels gives an undefined panel AUC. Retained skill is the mean percent error reduction over zero change after keeping the most confident cases in each seed. It does not establish observability.

|Panel|Actual %|Predicted %|Brier|Calibration gap|AUC|Top 10%|Top 25%|Top 50%|All|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Sound|43.00|81.37|0.4501|0.4276|0.4770|8.02|1.59|-1.18|-1.02|
|Center|43.10|76.89|0.4286|0.4218|0.5653|13.17|-10.94|-17.89|-14.41|
|Boundary|44.66|51.52|0.4209|0.4047|0.4716|-1.02|-5.05|-6.78|-3.37|

## Time comparison by panel

Sound is measured. Center and Boundary are simulations at two different heights. Practical compares 177 choices with equal report budgets. Same compares the 13 replays and six alternatives on the nominee's exact observation path.

|Panel|Groups|Risk|Best practical|Gain %|Best same|Gain %|
|---|---:|---:|---:|---:|---:|---:|
|Sound|4|1.01448|Resolve.Mix|-2.33 [-3.29, -0.26] 0/8|Resolve.Mix|-2.33 [-3.24, -0.25] 0/8|
|Center|12|1.15148|Hold|-15.15 [-20.19, -8.68] 0/8|Resolve.Likelihood|-0.37 [-4.95, -0.10] 0/8|
|Boundary|12|1.03410|Hold|-3.41 [-7.97, -0.32] 0/8|Resolve.Likelihood|-0.47 [-2.95, 0.12] 0/8|

## Time pooled risks

The per-panel rule takes the mean of different best comparator risks. Common uses the same comparator in every panel. Porous weights planes equally. Combined weights sound and porous equally. Study includes interventions.

|Group|Pool|Risk|Per-panel gain %|Common gain %|Common selection|
|---|---:|---:|---:|---:|---:|
|Porous|practical|1.09279|-9.28 [-13.52, -5.07] 0/8|-9.28 [-13.52, -4.23] 0/8|Hold|
|Porous|same|1.09279|-0.42 [-3.49, -0.20] 0/8|-0.42 [-2.92, -0.10] 0/8|Resolve.Likelihood|
|Porous|study|1.09279|-9.28 [-13.52, -5.16] 0/8|-9.28 [-13.52, -4.23] 0/8|Hold|
|Porous|trace|1.09279|53.52 [48.69, 57.00] 8/8|53.52 [48.69, 57.00] 8/8|Trace|
|Porous|stack|1.09279|99.98 [99.97, 99.98] 8/8|99.98 [99.97, 99.98] 8/8|CenterAKR|
|Porous|hold|1.09279|-9.28 [-13.52, -4.23] 0/8|-9.28 [-13.52, -4.23] 0/8|Hold|
|Porous|single|1.09279|-1.04 [-1.69, -0.62] 0/8|-1.04 [-1.69, -0.47] 0/8|Resolve.1|
|Combined|practical|1.05363|-5.82 [-7.98, -3.51] 0/8|-5.36 [-7.66, -2.47] 0/8|Hold|
|Combined|same|1.05363|-1.33 [-2.98, -0.51] 0/8|-0.04 [-2.59, 0.70] 4/8|Resolve.Spectrum|
|Combined|study|1.05363|-6.38 [-8.56, -4.16] 0/8|-5.36 [-7.66, -2.47] 0/8|Hold|
|Combined|trace|1.05363|41.86 [37.52, 45.15] 8/8|41.86 [37.52, 45.15] 8/8|Trace|
|Combined|stack|1.05363|99.99 [99.98, 99.99] 8/8|99.99 [99.98, 99.99] 8/8|CenterAKR|
|Combined|hold|1.05363|-5.36 [-7.66, -2.47] 0/8|-5.36 [-7.66, -2.47] 0/8|Hold|
|Combined|single|1.05363|-0.74 [-1.14, -0.47] 0/8|-0.48 [-0.88, -0.22] 1/8|Resolve.1|

## Time direct contrasts

Percent error reductions against each control. Single allows one fixed program out of four using the same weights. Coupling is the H43 nominee. Trace and the better of two adaptive kernel regressors (AKR) use fixed reports.

|Panel|Hold|Trace|Best AKR|Best fixed program|Coupling|DensePolicy|NoLong|
|---|---:|---:|---:|---:|---:|---:|---:|
|Sound|-1.45|20.33|99.99|-0.42|3.20|3.49|2.89|
|Center|-15.15|44.83|99.97|-1.45|5.57|5.46|5.88|
|Boundary|-3.41|60.46|99.98|-0.59|9.04|9.09|8.89|
|Porous|-9.28|53.52|99.98|-1.04|7.25|7.21|7.33|
|Combined|-5.36|41.86|99.99|-0.74|5.34|5.46|5.24|

## Time interventions

Paired gain with pointwise intervals. NoAdjust removes the conditional design correction. Within removes the between-hypothesis covariance. Known treats dynamics as if revealed. Those changes can alter the acquired values. All later changes hold the entire observation path fixed. A component can contribute without the full predictor surpassing competing methods.

|Intervention|Sound|Center|Boundary|Porous|Combined|
|---|---:|---:|---:|---:|---:|
|NoAdjust|0.01 [-0.01, 0.03] 4/8|0.00 [-0.00, 0.00] 3/8|-0.01 [-0.05, 0.02] 3/8|-0.01 [-0.02, 0.01] 2/8|-0.00 [-0.01, 0.01] 3/8|
|Within|-0.00 [-0.01, 0.00] 3/8|-0.00 [-0.00, 0.00] 3/8|-0.01 [-0.03, 0.01] 1/8|-0.00 [-0.02, 0.01] 1/8|-0.00 [-0.01, 0.00] 1/8|
|Known|-0.00 [-0.01, 0.01] 2/8|-0.00 [-0.00, 0.00] 3/8|-0.01 [-0.03, 0.01] 3/8|-0.00 [-0.01, 0.01] 3/8|-0.00 [-0.01, 0.00] 2/8|
|Raw|2.11 [1.45, 2.64] 8/8|5.45 [2.62, 7.47] 8/8|8.08 [5.78, 9.60] 8/8|6.72 [4.65, 8.22] 8/8|4.55 [3.36, 5.44] 8/8|
|Likelihood|1.59 [0.87, 2.14] 8/8|-0.37 [-1.24, 0.11] 0/8|-0.47 [-1.25, 0.20] 0/8|-0.42 [-0.97, 0.02] 0/8|0.56 [0.11, 0.92] 8/8|
|Censor|-0.13 [-0.36, 0.12] 0/8|-0.70 [-1.33, -0.07] 0/8|-1.15 [-1.76, -0.44] 0/8|-0.91 [-1.39, -0.37] 0/8|-0.53 [-0.82, -0.22] 0/8|
|NoWave|1.55 [0.82, 2.11] 8/8|0.01 [-0.01, 0.04] 8/8|-0.55 [-1.28, 0.04] 0/8|-0.25 [-0.61, 0.03] 0/8|0.62 [0.24, 0.94] 8/8|
|NoFlow|0.03 [0.02, 0.09] 8/8|-0.39 [-1.25, 0.08] 0/8|0.07 [-0.10, 0.25] 8/8|-0.17 [-0.63, 0.11] 0/8|-0.07 [-0.30, 0.08] 0/8|
|NegPhase|0.32 [0.05, 0.65] 8/8|-0.03 [-0.06, 0.04] 0/8|0.47 [-0.48, 1.67] 8/8|0.21 [-0.24, 0.76] 8/8|0.26 [-0.03, 0.58] 8/8|
|Free|0.42 [0.33, 0.52] 8/8|5.62 [3.36, 7.27] 8/8|8.20 [5.69, 9.91] 8/8|6.86 [4.98, 8.22] 8/8|3.87 [2.80, 4.67] 8/8|
|OnlyWave|-2.11 [-3.08, 0.39] 0/8|51.42 [40.02, 61.59] 8/8|22.23 [17.30, 28.20] 8/8|40.93 [33.40, 48.72] 8/8|25.89 [20.20, 32.41] 8/8|
|Spectrum|-2.16 [-3.10, 0.00] 0/8|2.20 [-4.95, 10.50] 8/8|1.47 [-1.84, 5.39] 8/8|1.86 [-2.91, 7.01] 8/8|-0.04 [-2.59, 2.96] 4/8|
|Sweeping|-0.81 [-2.43, 1.16] 0/8|3.03 [-2.32, 9.66] 8/8|-0.14 [-2.95, 3.47] 3/8|1.55 [-2.16, 5.84] 8/8|0.43 [-1.65, 2.97] 7/8|
|Mix|-2.33 [-3.24, -0.25] 0/8|3.03 [-2.38, 9.68] 8/8|2.14 [-0.74, 5.50] 8/8|2.61 [-1.20, 6.71] 8/8|0.30 [-1.75, 2.76] 7/8|
|Calm|-0.13 [-0.23, -0.07] 0/8|-0.27 [-0.51, -0.02] 0/8|-0.62 [-0.87, -0.31] 0/8|-0.43 [-0.61, -0.22] 0/8|-0.29 [-0.39, -0.17] 0/8|
|Allow|-0.08 [-0.23, 0.05] 0/8|-0.37 [-0.65, -0.05] 0/8|-0.82 [-1.25, -0.34] 0/8|-0.58 [-0.82, -0.29] 0/8|-0.34 [-0.48, -0.17] 0/8|
|Close|-0.07 [-0.41, 0.34] 3/8|-0.91 [-1.80, -0.03] 0/8|-1.35 [-2.21, -0.24] 0/8|-1.12 [-1.81, -0.32] 0/8|-0.61 [-1.03, -0.14] 0/8|
|Resonant|-2.89 [-3.74, -1.60] 0/8|-0.73 [-1.41, -0.08] 0/8|-0.71 [-1.52, 0.20] 0/8|-0.72 [-1.35, -0.08] 0/8|-1.75 [-2.28, -1.06] 0/8|
|Reverberant|-3.00 [-3.85, -1.72] 0/8|-0.72 [-1.42, -0.02] 0/8|-0.10 [-1.18, 1.19] 3/8|-0.43 [-1.16, 0.38] 0/8|-1.65 [-2.21, -0.91] 0/8|
|BalancedMix|-2.79 [-3.70, -1.48] 0/8|-0.01 [-0.05, 0.04] 1/8|-0.31 [-0.61, -0.02] 0/8|-0.15 [-0.29, -0.02] 0/8|-1.40 [-1.83, -0.78] 0/8|
|HighBand|-3.42 [-4.59, -1.66] 0/8|-0.31 [-0.58, -0.03] 0/8|-0.04 [-0.60, 0.61] 3/8|-0.18 [-0.53, 0.19] 0/8|-1.72 [-2.29, -0.85] 0/8|
|Amplify|-2.76 [-3.52, -1.60] 0/8|-0.83 [-1.72, 0.04] 0/8|0.21 [-1.13, 1.78] 7/8|-0.34 [-1.26, 0.66] 0/8|-1.49 [-2.10, -0.73] 0/8|

## Time whole rooms and runs

The competitors in each row were selected by the overall panel risk. The last column reselects the best practical competitor on the remaining rooms or runs after omitting this row. None of these are extra test systems.

|Panel|Unit|Windows|Risk|vs Hold %|vs practical %|vs same %|Omit gain %|
|---|---:|---:|---:|---:|---:|---:|---:|
|Sound|Room B|1536|1.03171|-3.17|-3.65|-3.65|-1.88|
|Sound|VR Lab|1536|0.95209|4.79|2.74|2.74|-2.80|
|Sound|Listening Room|1536|1.00329|-0.33|-2.53|-2.53|-2.22|
|Sound|Product Room|1536|1.03084|-3.08|-2.42|-2.42|-2.28|
|Center|C1|256|1.79888|-79.89|-79.89|0.05|-15.08|
|Center|C2|256|0.96533|3.47|3.47|0.05|-15.73|
|Center|C3|256|1.20566|-20.57|-20.57|0.42|-13.30|
|Center|C4|256|1.26680|-26.68|-26.68|-0.26|-13.17|
|Center|C5|256|1.10158|-10.16|-10.16|-0.76|-15.77|
|Center|C6|256|1.10644|-10.64|-10.64|0.12|-15.81|
|Center|C7|256|1.27914|-27.91|-27.91|-5.89|-14.68|
|Center|C8|256|1.15003|-15.00|-15.00|-0.11|-15.16|
|Center|C9|256|1.05375|-5.37|-5.37|0.14|-16.11|
|Center|C10|256|1.05518|-5.52|-5.52|-0.99|-16.16|
|Center|C11|256|1.22198|-22.20|-22.20|-1.65|-14.82|
|Center|C14|256|0.39418|60.58|60.58|3.18|-15.55|
|Boundary|C1|256|1.77009|-77.01|-77.01|0.04|-3.40|
|Boundary|C2|256|0.97950|2.05|2.05|-0.01|-3.44|
|Boundary|C3|256|1.14988|-14.99|-14.99|0.16|-2.31|
|Boundary|C4|256|1.14591|-14.59|-14.59|-0.88|-2.61|
|Boundary|C5|256|1.04575|-4.57|-4.57|-0.66|-3.34|
|Boundary|C6|256|1.04043|-4.04|-4.04|-2.24|-3.33|
|Boundary|C7|256|1.03348|-3.35|-3.35|0.39|-3.41|
|Boundary|C8|256|1.03616|-3.62|-3.62|-0.16|-3.38|
|Boundary|C9|256|1.04388|-4.39|-4.39|0.21|-3.25|
|Boundary|C10|256|1.05364|-5.36|-5.36|-2.40|-3.16|
|Boundary|C11|256|1.03256|-3.26|-3.26|-0.03|-3.43|
|Boundary|C14|256|0.82345|17.65|17.65|1.25|-5.90|

Equal room average skill vs zero change is -0.45%. The registered primary estimate pools absolute errors before division.

## Time measurement scales

ISOBEL uses a causal filter (Hz), stored-sample stride and first or last 64 time origins. Porous rows use spatial width in cells and first snapshot number. Here the comparator is selected within each cell for description only. The primary panel comparisons above use no such selection.

|Panel|Hz or width|Stride or start|Half|Windows|Risk|Practical|Gain %|Same gain %|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Sound|320|16|early|512|0.96473|Tested.3|1.03|1.23|
|Sound|320|16|late|512|1.09995|SymWide.Only|-10.09|-9.61|
|Sound|320|32|early|512|0.93574|Resolve.Likelihood|1.84|1.84|
|Sound|320|32|late|512|1.05920|Resolve.OnlyWave|-9.59|-9.59|
|Sound|320|48|early|512|0.93057|Hybrid.2|0.61|0.81|
|Sound|320|48|late|512|1.01847|Resolve.OnlyWave|-7.00|-7.00|
|Sound|860|8|early|512|1.04177|TraceJ0|-4.19|-3.85|
|Sound|860|8|late|512|1.04826|Hold|-4.83|-4.78|
|Sound|860|12|early|512|1.03558|Hold|-3.56|-2.74|
|Sound|860|12|late|512|1.04856|Resolve.Mix|-4.88|-4.88|
|Sound|860|16|early|512|1.03258|Hold|-3.26|-2.70|
|Sound|860|16|late|512|1.05401|Resolve.Spectrum|-5.49|-5.49|
|Center|20|1|-|192|1.11938|Hold|-11.94|-0.54|
|Center|20|2|-|192|1.13378|Hold|-13.38|-6.67|
|Center|20|3|-|192|1.04706|Hold|-4.71|-4.30|
|Center|20|4|-|192|1.14392|Hold|-14.39|-2.01|
|Center|40|1|-|192|1.20966|Hold|-20.97|-0.09|
|Center|40|2|-|192|1.12115|Hold|-12.11|-0.71|
|Center|40|3|-|192|1.07762|Hold|-7.76|-1.97|
|Center|40|4|-|192|1.14508|Hold|-14.51|-1.24|
|Center|60|1|-|192|1.24231|Hold|-24.23|-1.50|
|Center|60|2|-|192|1.10844|Hold|-10.84|0.09|
|Center|60|3|-|192|1.11271|Hold|-11.27|-2.81|
|Center|60|4|-|192|1.19015|Hold|-19.02|-0.25|
|Center|80|1|-|192|1.25507|Hold|-25.51|-0.84|
|Center|80|2|-|192|1.13150|Hold|-13.15|-0.98|
|Center|80|3|-|192|1.15765|Hold|-15.77|-0.92|
|Center|80|4|-|192|1.23355|Hold|-23.35|-1.95|
|Boundary|20|1|-|192|1.03329|Hold|-3.33|-2.01|
|Boundary|20|2|-|192|1.03543|Hold|-3.54|-0.40|
|Boundary|20|3|-|192|1.00068|Resolve.Sweeping|-2.31|-2.31|
|Boundary|20|4|-|192|1.03791|Hold|-3.79|-0.65|
|Boundary|40|1|-|192|1.04699|Hold|-4.70|-2.29|
|Boundary|40|2|-|192|1.03127|Hold|-3.13|-1.41|
|Boundary|40|3|-|192|1.02034|Hybrid.3|-3.26|-1.36|
|Boundary|40|4|-|192|1.02992|Hold|-2.99|-0.53|
|Boundary|60|1|-|192|1.01215|Witness.1|-1.54|-0.41|
|Boundary|60|2|-|192|1.01199|Hold|-1.20|-0.34|
|Boundary|60|3|-|192|1.02862|Hold|-2.86|-0.47|
|Boundary|60|4|-|192|1.04987|Hold|-4.99|-0.22|
|Boundary|80|1|-|192|1.04228|Hold|-4.23|-0.97|
|Boundary|80|2|-|192|1.04493|Hold|-4.49|-2.61|
|Boundary|80|3|-|192|1.05508|Hold|-5.51|-1.65|
|Boundary|80|4|-|192|1.06805|Hold|-6.80|-3.09|

## Time information value

First space is the fraction requesting four normal measurements first. Second space is the fraction buying lateral measurements at the second stage. Switch is the frequency of changing the second choice relative to Open, which cannot react to the four new values. Gains use the ratio of seed mean risks. The last two columns split the gap to the four-way hindsight minimum as percentages of the zero-change error. That minimum is unattainable.

|Panel|First space %|Second space %|Switch %|Gain vs Open %|vs Static %|vs Uniform %|First gap|Second gap|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Sound|95.87|50.98|4.24|-0.00|-0.01|0.03|3.14|3.58|
|Center|94.78|44.86|6.18|-0.01|-0.03|-0.98|9.85|7.70|
|Boundary|85.23|39.03|5.04|-0.01|0.00|-0.25|3.86|3.71|

## Time confidence and retained cases

The event is a strict win against zero change. The Brier score, ten-bin absolute calibration gap and rank AUC are averaged across seeds. Any seed with constant labels gives an undefined panel AUC. Retained skill is the mean percent error reduction over zero change after keeping the most confident cases in each seed. It does not establish observability.

|Panel|Actual %|Predicted %|Brier|Calibration gap|AUC|Top 10%|Top 25%|Top 50%|All|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Sound|42.18|82.96|0.4705|0.4531|0.4758|7.31|0.54|-1.83|-1.45|
|Center|42.59|77.84|0.4385|0.4337|0.5688|14.10|-12.86|-18.75|-15.15|
|Boundary|44.94|51.97|0.4288|0.4134|0.4683|-2.29|-5.00|-6.91|-3.41|

## Measured costs

Median over eight cards. Forecast seconds apply to all 12,288 windows on one card for the indicated rule at the time snapshot. They include the query ledger. Snapshots share the same fit. The fixed-step snapshot can exceed 270 seconds. Simulator and storage costs are outside the cap.

|Method|Parameters|Fixed seconds|Timed steps|Timed seconds|Forecast seconds|
|---|---:|---:|---:|---:|---:|
|Paths.Learned|3348440|131.17|67584|269.42|0.217|
|Coupling.Learned|3382680|145.29|60928|269.68|0.276|
|Focused.Learned|3382680|145.12|60928|269.80|0.278|
|March.Only|5602998|100.57|88064|269.59|0.079|
|Chart.Only|3683845|87.36|101376|269.64|0.096|
|Conv.Only|2183198|74.82|118528|269.62|0.053|
|Fourier.Only|2249822|75.90|116736|269.61|0.050|
|DeepONet.Only|4989286|58.75|150784|269.87|0.039|
|Attention.Only|2124190|93.10|95232|269.73|0.057|
|SymWide.Only|5153478|74.73|118528|269.78|0.049|
|Regress.Only|2679600|50.64|175360|269.80|0.041|
|TravelBig.Only|4192928|70.94|124928|269.78|0.063|
|OrderDense.Only|4105728|70.72|125440|269.83|0.068|
|OrderHybrid.Only|2521472|61.45|144384|269.77|0.067|
|Cone.Only|4016640|79.25|111872|269.77|0.086|
|Window.Only|4058192|87.34|101376|269.71|0.100|
|Branch.Only|2909504|79.84|111104|269.55|0.089|
|Repeat.Only|2887960|118.49|74752|269.60|0.156|
|Diagonal.Only|2887960|118.18|75008|269.59|0.156|
|Bridge.Only|2887960|118.34|75008|269.66|0.154|
|Position.Only|2887960|117.87|75264|269.77|0.152|
|DenseTime.Only|4216472|106.02|83712|269.56|0.126|
|DenseEdge.Only|4216472|106.03|83712|269.62|0.130|
|DenseMix.Only|4216472|106.10|83584|269.65|0.124|
|DenseSpace.Only|4216472|105.92|83712|269.51|0.126|
|Choice.Learned|2887960|117.40|75520|269.50|0.163|
|DensePolicy.Learned|4216472|105.10|84352|269.53|0.125|
|Balanced.Learned|2901080|108.55|81664|269.29|0.164|
|Junction.Learned|2901080|108.15|82176|269.88|0.165|
|NoPhaseJet.Learned|3382680|147.01|60160|269.54|0.283|
|NoLong.Learned|3382680|145.84|60672|269.31|0.280|
|NoJet.Learned|3382680|145.35|60928|269.42|0.267|
|Backward.Learned|3382680|145.52|60928|269.52|0.275|
|NoContinuation.Learned|3348440|132.79|66816|269.62|0.227|
|NoClosure.Learned|3348440|131.79|67328|269.64|0.218|
|NoDirection.Learned|3348440|131.64|67328|269.53|0.218|
|OnTime.Only|3382680|146.73|60416|269.49|0.270|
|OnEdge.Only|3382680|146.81|60288|269.24|0.278|
|OnMix.Only|3382680|146.77|60416|269.48|0.270|
|OnSpace.Only|3382680|146.17|60672|269.78|0.263|
|PathsTime.Only|3348440|132.63|66816|269.44|0.213|
|Resolve.Learned|3618370|232.13|38144|269.38|0.685|
|Witness.Learned|3444857|196.94|44800|268.82|0.448|
|Benefit.Learned|3525157|206.21|42752|268.86|0.476|
|Hybrid.Learned|3473178|205.45|43008|269.31|0.472|
|Tested.Learned|3625402|235.11|37632|269.71|0.522|
|Carry.Learned|3839545|207.32|42496|268.98|0.451|
|AdaptiveRoot.Learned|3434088|154.17|57344|269.15|0.276|
|Misalign.Learned|3839545|207.28|42496|268.98|0.457|
|Empty.Learned|3839545|208.79|42240|268.96|0.444|
|Blind.Learned|3382680|144.44|61312|269.23|0.264|

[All inference times](report/inference.csv) include the CPU comparisons and each adaptive program separately. [Training log](report/training.csv) lists every checkpoint.

[Unit risks](report/units.csv) / [Omit one unit](report/leave.csv) / [Scale and stride](report/strata.csv) / [All direct comparisons](report/paired.csv) / [Confidence bins](report/bins.csv) / [Action frequencies](report/sensing.csv)
