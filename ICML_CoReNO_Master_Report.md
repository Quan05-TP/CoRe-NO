# CoRe-NO v2 Complete Empirical & Protocol Verification Report

> **Protocol isolation note**: All results below are fresh post-fix **v2** runs generated after the Round-1 audit. Historical pre-fix JSONs (`local_3benchmarks_icml_report.json`, `icml2425_competitors_3bench_report.json`, `official_pdebench_icml_report.json`, `results/lake_v2/stage*.json`) are strictly **archival** and are never mixed into any table below. All paired 95% confidence intervals are pointwise, two-sided percentile bootstrap intervals (10,000 resamples), unadjusted for multiple comparisons.

## 1. Local RTX 4060 Synthetic PDE Suite (45/45 Ensembles Complete)

- Status: **complete** (`total_elapsed_min=26.38`), Seeds `[13, 29, 47]`, `1000` AdamW steps/seed, Gate `{'support_mode': 'radius', 'support_beta': 0.35, 'support_eta': 0.05, 'support_quantile': 0.95}`.
- Source JSONs: [local_3benchmarks_v2_report.json](results/local_3benchmarks_v2_report.json), [local_v2_physics_diagnostics.json](results/local_v2_physics_diagnostics.json).

### Bench1_ForcedConvDiff
- `CoReNO_mean_lambda`: ID `0.9975`, OOD `0.57`.

| Model | Params | ID RMSE | OOD RMSE | OOD nRMSE | OOD Front MAE | OOD Peak Grad Ratio | OOD Collapse F1 | OOD Event F1 | CoReNO - Model OOD RMSE (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PurePhysics | 0 | 1.3595 | 2.8470 | 0.2358 | 0.1083 | 1.6392 | 0.7804 | 0.6667 | `-0.6928` [-0.7495, -0.6387] **WIN** |
| CoReNO | 700,555 | 1.0854 | 2.1542 | 0.1997 | 0.0701 | 1.1992 | 0.7312 | 0.7103 | baseline |
| FNO_PriorResidual | 1,020,389 | 1.0617 | 1.9478 | 0.2471 | 0.0969 | 1.1123 | 0.7794 | 0.5977 | `+0.2064` [0.1232, 0.2886] **LOSS** |
| TCN_PriorResidual | 674,973 | 1.0806 | 1.9725 | 0.2097 | 0.1021 | 1.2379 | 0.0821 | 0.1935 | `+0.1816` [0.1191, 0.2426] **LOSS** |
| APHYNITY_Hybrid | 789,125 | 1.0415 | 1.7373 | 0.2318 | 0.0723 | 0.9307 | 0.7855 | 0.6606 | `+0.4168` [0.3093, 0.5262] **LOSS** |
| Operator_ProbConserv | 674,844 | 1.3441 | 2.8132 | 0.2663 | 0.1691 | 0.8140 | 0.0288 | 0.0000 | `-0.6590` [-0.7686, -0.5576] **WIN** |
| Localized_FNO | 1,104,677 | 1.2462 | 3.0802 | 0.3618 | 0.1316 | 0.6721 | 0.2880 | 0.0370 | `-0.9261` [-1.1165, -0.7400] **WIN** |
| FNO1D | 1,019,429 | 1.2501 | 3.1094 | 0.3912 | 0.1338 | 0.7207 | 0.1642 | 0.2154 | `-0.9553` [-1.1535, -0.7657] **WIN** |
| TCN_MultiTask | 673,613 | 1.3142 | 2.8569 | 0.3292 | 0.1443 | 0.5405 | 0.1410 | 0.0299 | `-0.7027` [-0.8769, -0.5344] **WIN** |
| DeepONet | 711,149 | 1.2520 | 3.0533 | 0.4084 | 0.1189 | 0.5123 | 0.1841 | 0.4211 | `-0.8991` [-1.0914, -0.7101] **WIN** |
| Abl_wo_SupportGate | 700,555 | 1.0845 | 1.9450 | 0.1901 | 0.0435 | 1.0727 | 0.4278 | 0.3291 | `+0.2092` [0.1549, 0.2667] **LOSS** |
| Abl_wo_HystGate | 700,555 | 1.0743 | 2.1413 | 0.1993 | 0.0710 | 1.1961 | 0.6894 | 0.6733 | `+0.0129` [0.0033, 0.0221] **LOSS** |
| Abl_wo_Warp | 700,555 | 1.1017 | 2.1891 | 0.2058 | 0.0976 | 1.2525 | 0.6051 | 0.5684 | `-0.0349` [-0.0556, -0.0138] **WIN** |
| Abl_wo_Proto | 700,555 | 1.0691 | 2.1799 | 0.2016 | 0.0696 | 1.2085 | 0.7039 | 0.6596 | `-0.0257` [-0.0329, -0.0185] **WIN** |
| Abl_wo_Physics | 698,731 | 1.2988 | 4.7531 | 0.7822 | 0.1405 | 0.4119 | 0.2794 | 0.2857 | `-2.5989` [-2.8827, -2.3136] **WIN** |
| Abl_wo_OrthoProj | 700,555 | 1.0828 | 1.9809 | 0.1925 | 0.0732 | 1.1782 | 0.6573 | 0.6875 | `+0.1732` [0.1516, 0.1937] **LOSS** |

### Bench2_TwoPhaseStefan
- `CoReNO_mean_lambda`: ID `0.9973`, OOD `0.4177`.

| Model | Params | ID RMSE | OOD RMSE | OOD nRMSE | OOD Front MAE | OOD Peak Grad Ratio | OOD Collapse F1 | OOD Event F1 | CoReNO - Model OOD RMSE (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PurePhysics | 0 | 0.6546 | 2.2633 | 0.3847 | 0.1065 | 0.8452 | 0.4297 | 0.6122 | `-0.2326` [-0.2482, -0.2174] **WIN** |
| CoReNO | 700,555 | 0.0867 | 2.0306 | 0.3541 | 0.0992 | 0.7901 | 0.5489 | 0.7097 | baseline |
| FNO_PriorResidual | 1,020,389 | 0.0868 | 1.7251 | 0.3120 | 0.1069 | 0.8194 | 0.6264 | 0.7429 | `+0.3055` [0.2592, 0.3500] **LOSS** |
| TCN_PriorResidual | 674,973 | 0.0921 | 1.7643 | 0.3069 | 0.0942 | 0.8069 | 0.5923 | 0.6984 | `+0.2663` [0.1998, 0.3310] **LOSS** |
| APHYNITY_Hybrid | 789,125 | 0.1005 | 1.6956 | 0.3498 | 0.1647 | 0.9334 | 0.7491 | 0.8831 | `+0.3351` [0.2873, 0.3840] **LOSS** |
| Operator_ProbConserv | 674,844 | 0.5293 | 2.6134 | 0.4604 | 0.1516 | 2.6057 | 0.2382 | 0.3509 | `-0.5827` [-0.6537, -0.5154] **WIN** |
| Localized_FNO | 1,104,677 | 0.1266 | 4.5656 | 0.7975 | 0.2410 | 0.4512 | 0.3287 | 0.2971 | `-2.5350` [-2.8092, -2.2733] **WIN** |
| FNO1D | 1,019,429 | 0.1326 | 4.6748 | 0.8142 | 0.2645 | 0.7329 | 0.3923 | 0.2924 | `-2.6442` [-2.9451, -2.3592] **WIN** |
| TCN_MultiTask | 673,613 | 0.1542 | 5.3267 | 0.7575 | 0.1854 | 0.3076 | 0.4306 | 0.3707 | `-3.2961` [-3.6044, -2.9965] **WIN** |
| DeepONet | 711,149 | 0.1434 | 5.3255 | 0.7829 | 0.1653 | 0.3567 | 0.2005 | 0.3149 | `-3.2949` [-3.5635, -3.0311] **WIN** |
| Abl_wo_SupportGate | 700,555 | 0.0864 | 1.8144 | 0.3465 | 0.1398 | 0.8125 | 0.6655 | 0.7901 | `+0.2163` [0.1852, 0.2478] **LOSS** |
| Abl_wo_HystGate | 700,555 | 0.0868 | 2.0443 | 0.3538 | 0.1009 | 0.7849 | 0.5427 | 0.6952 | `-0.0136` [-0.0168, -0.0106] **WIN** |
| Abl_wo_Warp | 700,555 | 0.0866 | 2.0319 | 0.3537 | 0.1033 | 0.7843 | 0.5558 | 0.7065 | `-0.0013` [-0.0046, 0.0019] **tie** |
| Abl_wo_Proto | 700,555 | 0.0865 | 2.0262 | 0.3519 | 0.0961 | 0.7900 | 0.5458 | 0.6984 | `+0.0044` [0.0018, 0.0070] **LOSS** |
| Abl_wo_Physics | 698,731 | 0.2036 | 7.5110 | 0.7042 | 0.2934 | 0.1713 | 0.2529 | 0.0397 | `-5.4804` [-5.9189, -5.0410] **WIN** |
| Abl_wo_OrthoProj | 700,555 | 0.0872 | 2.0357 | 0.3517 | 0.1365 | 0.7884 | 0.5057 | 0.6702 | `-0.0051` [-0.0085, -0.0017] **WIN** |

**Stefan liquid-fraction ($f_{\text{liq}}=0.5$) interface & enthalpy closure audit** (`PurePhysics` native finite-volume replay):
- `test_id`: TP=749, FP=62, FN=95, Existence F1=0.9051, Cond. Interface MAE=0.0843, Daily enthalpy closure RMSE=0.0305, max cached diff=0.000178.
- `test_ood`: TP=1354, FP=49, FN=283, Existence F1=0.8908, Cond. Interface MAE=0.0737, Daily enthalpy closure RMSE=0.0688, max cached diff=0.003878.

### Bench3_ForcedBurgers
- `CoReNO_mean_lambda`: ID `0.9987`, OOD `0.564`.

| Model | Params | ID RMSE | OOD RMSE | OOD nRMSE | OOD Front MAE | OOD Peak Grad Ratio | OOD Collapse F1 | OOD Event F1 | CoReNO - Model OOD RMSE (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PurePhysics | 0 | 0.3388 | 0.4371 | 0.1638 | 0.3467 | 0.2367 | 0.8201 | 0.8991 | `-0.0550` [-0.0618, -0.0484] **WIN** |
| CoReNO | 700,459 | 0.0566 | 0.3822 | 0.1420 | 0.1224 | 0.3436 | 0.8121 | 0.8792 | baseline |
| FNO_PriorResidual | 1,020,293 | 0.0560 | 0.3890 | 0.1394 | 0.1307 | 0.7086 | 0.6084 | 0.7472 | `-0.0068` [-0.0156, 0.0022] **tie** |
| TCN_PriorResidual | 674,837 | 0.0683 | 0.4003 | 0.1460 | 0.1342 | 0.3708 | 0.6002 | 0.6904 | `-0.0181` [-0.0232, -0.0132] **WIN** |
| APHYNITY_Hybrid | 789,029 | 0.0730 | 0.3806 | 0.1384 | 0.1163 | 0.6178 | 0.6895 | 0.7829 | `+0.0016` [-0.0066, 0.0097] **tie** |
| Operator_ProbConserv | 674,708 | 0.1342 | 0.6679 | 0.2284 | 0.2895 | 0.5780 | 0.2505 | 0.2520 | `-0.2858` [-0.3335, -0.2399] **WIN** |
| Localized_FNO | 1,104,581 | 0.0572 | 0.9819 | 0.3189 | 0.1439 | 0.3460 | 0.7886 | 0.5888 | `-0.5997` [-0.6744, -0.5254] **WIN** |
| FNO1D | 1,019,333 | 0.0585 | 1.0501 | 0.3428 | 0.1771 | 0.3793 | 0.5743 | 0.5000 | `-0.6680` [-0.7454, -0.5920] **WIN** |
| TCN_MultiTask | 673,477 | 0.0794 | 1.2027 | 0.3968 | 0.1459 | 0.2553 | 0.6890 | 0.4451 | `-0.8205` [-0.9062, -0.7345] **WIN** |
| DeepONet | 711,013 | 0.0973 | 1.3325 | 0.4400 | 0.1592 | 0.2361 | 0.5000 | 0.2781 | `-0.9504` [-1.0397, -0.8622] **WIN** |
| Abl_wo_SupportGate | 700,459 | 0.0575 | 0.3989 | 0.1459 | 0.1336 | 0.5494 | 0.5998 | 0.6987 | `-0.0167` [-0.0220, -0.0117] **WIN** |
| Abl_wo_HystGate | 700,459 | 0.0569 | 0.3759 | 0.1394 | 0.1248 | 0.3479 | 0.8254 | 0.8996 | `+0.0063` [0.0048, 0.0079] **LOSS** |
| Abl_wo_Warp | 700,459 | 0.0584 | 0.3782 | 0.1402 | 0.1194 | 0.3485 | 0.8344 | 0.9061 | `+0.0040` [0.0027, 0.0052] **LOSS** |
| Abl_wo_Proto | 700,459 | 0.0570 | 0.3557 | 0.1314 | 0.1251 | 0.2963 | 0.7991 | 0.9077 | `+0.0265` [0.0246, 0.0283] **LOSS** |
| Abl_wo_Physics | 698,635 | 0.0558 | 1.8772 | 0.6516 | 0.1470 | 0.2176 | 0.5862 | 0.0255 | `-1.4951` [-1.6097, -1.3802] **WIN** |
| Abl_wo_OrthoProj | 700,459 | 0.0558 | 0.3857 | 0.1429 | 0.1225 | 0.3414 | 0.8247 | 0.9069 | `-0.0035` [-0.0072, 0.0002] **tie** |

## 2. Official PDEBench Causal Forward Suite v2 (Remote RTX 5090)

- Protocol: **causal_forward_v2**, Seeds `[13, 29, 47]`, `1500` steps, `batch_size=256`, Gate `{'support_mode': 'radius', 'support_beta': 0.35, 'support_eta': 0.05, 'support_quantile': 0.95}`.
- Source JSON: [official_pdebench_causal_v2_report.json](results/official_pdebench_causal_v2_report.json) (Log: [pdebench_causal_v2.log](results/pdebench_causal_v2.log)).

### PDEBench_1D_DiffSorp (`1D_diff-sorp_NA_NA.h5`, 21 Models x 3 Seeds)
- Automated bytewise causal tamper test (`tamper_max_diff`): `{'forcing_seq': 0.0, 'static_inv': 0.0, 'support_vec': 0.0, 'u0': 0.0, 'phys_grid': 0.0, 'phys_hyst': 0.0, 's_query': 0.0}` (ALL `0.0`).
- SHA-256 initial-condition split intersections: `{'train__val': 0, 'train__id': 0, 'train__ood_init_tail': 0, 'val__id': 0, 'val__ood_init_tail': 0, 'id__ood_init_tail': 0}` (ALL `0`).
- Inner 4-fold OOF prior selection + full-train prior diffusivity: `[0.00016526936203214692]`.

| Model | Params | ID RMSE (nRMSE) | OOD-Init RMSE | OOD-Time RMSE | OOD-Joint RMSE (nRMSE) | CoReNO - Model OOD-Joint RMSE (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| PurePhysics | 0 | 0.0373 (0.1015) | 0.0427 | 0.0539 | 0.0583 (0.1290) | `-0.0468` [-0.0487, -0.0449] **WIN** |
| CoReNO | 694,347 | 0.0056 (0.0160) | 0.0088 | 0.0070 | 0.0116 (0.0256) | baseline |
| FNO_PriorResidual | 1,012,709 | 0.0092 (0.0262) | 0.0140 | 0.0105 | 0.0171 (0.0383) | `-0.0055` [-0.0057, -0.0054] **WIN** |
| TCN_PriorResidual | 598,677 | 0.0077 (0.0218) | 0.0147 | 0.0126 | 0.0200 (0.0444) | `-0.0084` [-0.0087, -0.0082] **WIN** |
| APHYNITY_Hybrid | 781,349 | 0.0091 (0.0260) | 0.0150 | 0.0105 | 0.0181 (0.0405) | `-0.0065` [-0.0067, -0.0064] **WIN** |
| Operator_ProbConserv | 598,548 | 0.0290 (0.0769) | 0.0312 | 0.0458 | 0.0488 (0.1084) | `-0.0373` [-0.0384, -0.0362] **WIN** |
| Localized_FNO | 1,096,997 | 0.0125 (0.0355) | 0.0234 | 0.0312 | 0.0412 (0.0896) | `-0.0296` [-0.0303, -0.0290] **WIN** |
| FNO1D | 1,011,749 | 0.0108 (0.0303) | 0.0263 | 0.0291 | 0.0427 (0.0937) | `-0.0312` [-0.0317, -0.0306] **WIN** |
| TCN_MultiTask | 597,317 | 0.0106 (0.0298) | 0.0219 | 0.0203 | 0.0348 (0.0762) | `-0.0232` [-0.0235, -0.0230] **WIN** |
| DeepONet | 634,853 | 0.0059 (0.0167) | 0.0095 | 0.0168 | 0.0229 (0.0483) | `-0.0113` [-0.0115, -0.0111] **WIN** |
| Abl_wo_SupportGate | 694,347 | 0.0057 (0.0162) | 0.0080 | 0.0070 | 0.0097 (0.0216) | `+0.0019` [0.0016, 0.0021] **LOSS** |
| Abl_wo_HystGate | 694,347 | 0.0057 (0.0164) | 0.0091 | 0.0072 | 0.0117 (0.0259) | `-0.0001` [-0.0001, -0.0001] **WIN** |
| Abl_wo_Warp | 694,347 | 0.0082 (0.0231) | 0.0160 | 0.0123 | 0.0215 (0.0474) | `-0.0099` [-0.0104, -0.0095] **WIN** |
| Abl_wo_Proto | 694,347 | 0.0073 (0.0208) | 0.0121 | 0.0136 | 0.0200 (0.0439) | `-0.0084` [-0.0087, -0.0082] **WIN** |
| Abl_wo_Physics | 692,523 | 0.0091 (0.0259) | 0.0233 | 0.0214 | 0.0428 (0.0941) | `-0.0313` [-0.0321, -0.0304] **WIN** |
| Abl_wo_OrthoProj | 694,347 | 0.0053 (0.0150) | 0.0095 | 0.0062 | 0.0119 (0.0264) | `-0.0003` [-0.0004, -0.0003] **WIN** |
| DeepONet_PriorResidual | 670,485 | 0.0053 (0.0151) | 0.0064 | 0.0063 | 0.0081 (0.0182) | `+0.0034` [0.0031, 0.0038] **LOSS** |
| PatchTST | 769,493 | 0.0230 (0.0638) | 0.0299 | 0.0266 | 0.0295 (0.0664) | `-0.0179` [-0.0180, -0.0178] **WIN** |
| Mamba_MultiTask | 871,925 | 0.0108 (0.0306) | 0.0278 | 0.0176 | 0.0239 (0.0520) | `-0.0123` [-0.0126, -0.0120] **WIN** |
| PGNN_PhysLoss | 597,317 | 0.0102 (0.0285) | 0.0201 | 0.0205 | 0.0326 (0.0712) | `-0.0210` [-0.0212, -0.0209] **WIN** |
| ProbConserv_LearnedMean | 598,821 | 0.0066 (0.0181) | 0.0094 | 0.0131 | 0.0183 (0.0405) | `-0.0067` [-0.0069, -0.0065] **WIN** |

### PDEBench_1D_Burgers_OOD_Nu (`1D_Burgers_Sols_Nu{0.1,0.01,0.001}.hdf5`, 20 Models x 3 Seeds)
- Automated bytewise causal tamper test (`tamper_max_diff`): `{'forcing_seq': 0.0, 'static_inv': 0.0, 'support_vec': 0.0, 'u0': 0.0, 'phys_grid': 0.0, 'phys_hyst': 0.0, 's_query': 0.0}` (ALL `0.0`).
- SHA-256 native IC intersections: `{'train__val': 0, 'train__id': 0, 'train__ood_nu': 0, 'val__id': 0, 'val__ood_nu': 0, 'id__ood_nu': 0}` (ALL `0`).
- SHA-256 projected IC intersections: `{'train__val': 0, 'train__id': 0, 'train__ood_nu': 0, 'val__id': 0, 'val__ood_nu': 0, 'id__ood_nu': 0}` (ALL `0`).
- Inner 4-fold OOF prior selection + full-train linear Burgers prior: `[1.0, 8]`.

| Model | Params | ID RMSE (nRMSE) | OOD-Nu RMSE (nRMSE) | OOD Moment MAE | OOD Front MAE | OOD Collapse F1 | OOD Event F1 | CoReNO - Model OOD-Nu RMSE (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| PurePhysics | 0 | 0.0828 (0.2150) | 0.2062 (0.5141) | 0.0000 | 0.3189 | 0.8364 | 0.5000 | `-0.0712` [-0.0784, -0.0641] **WIN** |
| CoReNO | 694,347 | 0.0538 (0.1596) | 0.1350 (0.3466) | 0.0002 | 0.1469 | 0.8467 | 0.6111 | baseline |
| FNO_PriorResidual | 1,012,709 | 0.0536 (0.1606) | 0.1369 (0.3352) | 0.0089 | 0.1428 | 0.7928 | 0.4941 | `-0.0018` [-0.0047, 0.0010] **tie** |
| TCN_PriorResidual | 598,677 | 0.0702 (0.1960) | 0.1608 (0.3936) | 0.0158 | 0.1902 | 0.7093 | 0.1206 | `-0.0257` [-0.0287, -0.0228] **WIN** |
| APHYNITY_Hybrid | 781,349 | 0.0551 (0.1643) | 0.1418 (0.3568) | 0.0111 | 0.1418 | 0.7278 | 0.2569 | `-0.0068` [-0.0097, -0.0040] **WIN** |
| Operator_ProbConserv | 598,548 | 0.1042 (0.2584) | 0.1660 (0.3835) | 0.0000 | 0.3925 | 0.5254 | 0.0000 | `-0.0310` [-0.0349, -0.0271] **WIN** |
| Localized_FNO | 1,096,997 | 0.0668 (0.1924) | 0.1440 (0.3291) | 0.0230 | 0.2121 | 0.6794 | 0.1611 | `-0.0089` [-0.0138, -0.0040] **WIN** |
| FNO1D | 1,011,749 | 0.0581 (0.1646) | 0.1406 (0.3200) | 0.0150 | 0.2013 | 0.7235 | 0.2524 | `-0.0055` [-0.0105, -0.0004] **WIN** |
| TCN_MultiTask | 597,317 | 0.1041 (0.2690) | 0.1749 (0.4013) | 0.0503 | 0.2861 | 0.5635 | 0.0000 | `-0.0399` [-0.0452, -0.0346] **WIN** |
| DeepONet | 634,853 | 0.1042 (0.2742) | 0.1715 (0.3953) | 0.0427 | 0.2406 | 0.5788 | 0.0000 | `-0.0364` [-0.0415, -0.0313] **WIN** |
| Abl_wo_SupportGate | 694,347 | 0.0539 (0.1600) | 0.1324 (0.3378) | 0.0002 | 0.1420 | 0.8342 | 0.6423 | `+0.0026` [0.0014, 0.0038] **LOSS** |
| Abl_wo_HystGate | 694,347 | 0.0540 (0.1596) | 0.1349 (0.3480) | 0.0002 | 0.1429 | 0.8117 | 0.6192 | `+0.0002` [-0.0009, 0.0012] **tie** |
| Abl_wo_Warp | 694,347 | 0.0536 (0.1587) | 0.1359 (0.3472) | 0.0002 | 0.1454 | 0.8291 | 0.6075 | `-0.0008` [-0.0017, 0.0000] **tie** |
| Abl_wo_Proto | 694,347 | 0.0539 (0.1601) | 0.1335 (0.3425) | 0.0002 | 0.1459 | 0.8344 | 0.6192 | `+0.0015` [0.0007, 0.0024] **LOSS** |
| Abl_wo_Physics | 692,523 | 0.1046 (0.2672) | 0.1777 (0.3985) | 0.0674 | 0.1998 | 0.5807 | 0.0000 | `-0.0427` [-0.0514, -0.0343] **WIN** |
| Abl_wo_OrthoProj | 694,347 | 0.0536 (0.1590) | 0.1353 (0.3451) | 0.0101 | 0.1458 | 0.8467 | 0.6330 | `-0.0003` [-0.0012, 0.0006] **tie** |
| DeepONet_PriorResidual | 670,485 | 0.0747 (0.2051) | 0.1773 (0.4391) | 0.0015 | 0.1976 | 0.8032 | 0.2732 | `-0.0423` [-0.0466, -0.0378] **WIN** |
| PatchTST | 769,493 | 0.1099 (0.2861) | 0.1696 (0.3917) | 0.0363 | 0.2493 | 0.5373 | 0.0000 | `-0.0346` [-0.0398, -0.0295] **WIN** |
| Mamba_MultiTask | 871,925 | 0.1078 (0.2857) | 0.1866 (0.4217) | 0.0707 | 0.3751 | 0.5434 | 0.0000 | `-0.0516` [-0.0575, -0.0459] **WIN** |
| PGNN_PhysLoss | 597,317 | 0.1048 (0.2729) | 0.1798 (0.4093) | 0.0587 | 0.2803 | 0.5585 | 0.0000 | `-0.0448` [-0.0506, -0.0390] **WIN** |

## 3. GlobalLakeBench-13K Strictly Nested v2 (Dual RTX 5090)

- Protocol: Strict 4-fold inner OOF Stage-1 prior cross-fitting inside `tr` ONLY (excluding BOTH `va` and `te` from every Stage-1 fit), verified by per-suite group ID manifests (`results/lake_v2/nested_v2/stage1_{outer4,loco_southhem,loco_europe}/manifest.json`, zero overlap with `va | te`).
- Training budget: 15 neural models x 3 seeds `(13, 29, 47)` x `5,000` steps x `batch_size=2,048` (`10.24M` profile draws/seed) + 3-seed `XGBHuber` + `PurePhysics` + `Classical_1D_PDE` = **18 models per suite**.
- Statistical inference: 10,000-resample 2.5-deg weather-cell cluster paired bootstrap (two-sided 95% CIs) covering Tier-1 RMSE, All-lake RMSE, Tier-2 `zth` MAE, and pooled strict Turnover F1 ([stage5_cluster_bootstrap_v2_all3_report.json](results/lake_v2/nested_v2/stage5_cluster_bootstrap_v2_all3_report.json)).

### Nested Suite: `outer4` (tr=9250, va=1320, te=2639)
- Stage-1 zero-leakage manifest: `full_fit=384` lakes (all in `tr`, `0` in `va|te`); inner 4-fold fit sizes `[384, 384, 384, 384]`.
- `CoReNO_support_audit`: `{'train_mean_lambda': 0.9807, 'test_mean_lambda': 0.9903, 'test_mean_dM2': 0.746, 'test_mean_dM_radius': 0.808}`.

| Model | Tier-1 RMSE | All RMSE | Tier-2 zth MAE (m) | Strict Turn F1 | Winter Inv F1 | Strat F1 | Cluster CI vs CoReNO: Tier-1 | Cluster CI vs CoReNO: All RMSE | Cluster CI vs CoReNO: Turn F1 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| PurePhysics | 2.9534 | 2.9664 | 1.7966 | 0.5173 | 0.3786 | 0.8534 | `-0.8471` [-1.0089, -0.7140] **WIN** | `-0.8535` [-0.9776, -0.7307] **WIN** | `-0.0145` [-0.0811, 0.0412] **tie** |
| CoReNO | 2.1063 | 2.1130 | 1.5005 | 0.5028 | 0.8583 | 0.8698 | baseline | baseline | baseline |
| FNO_PriorResidual | 2.0631 | 2.0573 | 1.5033 | 0.5096 | 0.8507 | 0.8572 | `+0.0432` [0.0140, 0.0657] **LOSS** | `+0.0557` [0.0290, 0.0806] **LOSS** | `-0.0067` [-0.0399, 0.0287] **tie** |
| TCN_PriorResidual | 2.0801 | 2.0621 | 1.4683 | 0.4911 | 0.8526 | 0.8629 | `+0.0262` [-0.0005, 0.0480] **tie** | `+0.0509` [0.0242, 0.0745] **LOSS** | `+0.0117` [-0.0272, 0.0516] **tie** |
| DeepONet_PriorResidual | 2.0925 | 2.0883 | 1.4663 | 0.4738 | 0.7779 | 0.8722 | `+0.0138` [-0.0126, 0.0374] **tie** | `+0.0247` [0.0013, 0.0456] **LOSS** | `+0.0290` [-0.0519, 0.1122] **tie** |
| APHYNITY_Hybrid | 2.0933 | 2.0792 | 1.4769 | 0.4543 | 0.6632 | 0.8684 | `+0.0130` [-0.0309, 0.0435] **tie** | `+0.0337` [-0.0049, 0.0676] **tie** | `+0.0486` [0.0113, 0.0847] **WIN** |
| Operator_ProbConserv | 2.5125 | 2.4609 | 1.6179 | 0.4678 | 0.5048 | 0.8651 | `-0.4062` [-0.4860, -0.3157] **WIN** | `-0.3479` [-0.4305, -0.2526] **WIN** | `+0.0351` [-0.0146, 0.0866] **tie** |
| Localized_FNO | 2.0810 | 2.0425 | 1.4943 | 0.4934 | 0.8056 | 0.8602 | `+0.0253` [-0.0045, 0.0538] **tie** | `+0.0704` [0.0438, 0.0925] **LOSS** | `+0.0094` [-0.0302, 0.0620] **tie** |
| FNO1D | 2.0729 | 2.0461 | 1.5029 | 0.5029 | 0.8276 | 0.8525 | `+0.0334` [0.0101, 0.0615] **LOSS** | `+0.0669` [0.0414, 0.0896] **LOSS** | `-0.0001` [-0.0394, 0.0474] **tie** |
| TCN_MultiTask | 2.0609 | 2.0476 | 1.4540 | 0.4726 | 0.8389 | 0.8617 | `+0.0454` [0.0155, 0.0715] **LOSS** | `+0.0654` [0.0329, 0.0929] **LOSS** | `+0.0303` [-0.0080, 0.0677] **tie** |
| Abl_wo_SupportGate | 2.0991 | 2.1058 | 1.4789 | 0.4964 | 0.8735 | 0.8722 | `+0.0072` [-0.0127, 0.0183] **tie** | `+0.0072` [-0.0122, 0.0239] **tie** | `+0.0064` [-0.0159, 0.0234] **tie** |
| Abl_wo_HystGate | 2.0896 | 2.1007 | 1.5153 | 0.4963 | 0.8677 | 0.8703 | `+0.0166` [0.0007, 0.0273] **LOSS** | `+0.0123` [-0.0067, 0.0275] **tie** | `+0.0066` [-0.0325, 0.0494] **tie** |
| Abl_wo_Warp | 2.0936 | 2.1058 | 1.4707 | 0.4935 | 0.8728 | 0.8699 | `+0.0127` [-0.0102, 0.0248] **tie** | `+0.0072` [-0.0156, 0.0259] **tie** | `+0.0093` [-0.0103, 0.0242] **tie** |
| Abl_wo_Proto | 2.1158 | 2.1286 | 1.5154 | 0.4829 | 0.8761 | 0.8642 | `-0.0095` [-0.0235, 0.0025] **tie** | `-0.0157` [-0.0318, 0.0001] **tie** | `+0.0200` [-0.0152, 0.0593] **tie** |
| Abl_wo_OrthoProj | 2.0662 | 2.0590 | 1.4781 | 0.4800 | 0.8692 | 0.8592 | `+0.0401` [0.0238, 0.0560] **LOSS** | `+0.0540` [0.0316, 0.0744] **LOSS** | `+0.0228` [-0.0043, 0.0516] **tie** |
| Abl_wo_Physics | 2.1502 | 2.1445 | 1.4749 | 0.5100 | 0.8725 | 0.8573 | `-0.0439` [-0.1177, -0.0005] **WIN** | `-0.0316` [-0.0887, 0.0109] **tie** | `-0.0071` [-0.0567, 0.0351] **tie** |
| XGBHuber | 2.1726 | 2.2094 | 1.7447 | 0.2648 | 0.8709 | 0.8515 | `-0.0664` [-0.1371, -0.0205] **WIN** | `-0.0964` [-0.1612, -0.0481] **WIN** | `+0.2381` [0.1595, 0.3195] **WIN** |
| Classical_1D_PDE | 3.0323 | 3.0333 | 1.8255 | 0.4824 | 0.3383 | 0.8468 | `-0.9260` [-1.0928, -0.7726] **WIN** | `-0.9203` [-1.0545, -0.7777] **WIN** | `+0.0204` [-0.0296, 0.0711] **tie** |

### Nested Suite: `loco_southhem` (tr=10527, va=2553, te=129)
- Stage-1 zero-leakage manifest: `full_fit=384` lakes (all in `tr`, `0` in `va|te`); inner 4-fold fit sizes `[384, 384, 384, 384]`.
- `CoReNO_support_audit`: `{'train_mean_lambda': 0.9699, 'test_mean_lambda': 0.9517, 'test_mean_dM2': 1.5, 'test_mean_dM_radius': 1.168}`.

| Model | Tier-1 RMSE | All RMSE | Tier-2 zth MAE (m) | Strict Turn F1 | Winter Inv F1 | Strat F1 | Cluster CI vs CoReNO: Tier-1 | Cluster CI vs CoReNO: All RMSE | Cluster CI vs CoReNO: Turn F1 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| PurePhysics | 2.9819 | 2.7745 | 6.9707 | — | 0.2010 | 0.4199 | `-0.9920` [-1.6111, -0.3242] **WIN** | `-0.8909` [-1.5488, -0.3390] **WIN** | n/a (0 strict events) |
| CoReNO | 1.9899 | 1.8836 | 4.9715 | — | 0.5338 | 0.4385 | baseline | baseline | baseline |
| FNO_PriorResidual | 1.8032 | 1.7504 | 5.1205 | — | 0.6528 | 0.3401 | `+0.1866` [-0.0593, 0.4624] **tie** | `+0.1332` [-0.0103, 0.2702] **tie** | n/a (0 strict events) |
| TCN_PriorResidual | 1.9175 | 1.7938 | 5.9774 | — | 0.6307 | 0.4080 | `+0.0723` [-0.1460, 0.3183] **tie** | `+0.0898` [-0.0619, 0.2407] **tie** | n/a (0 strict events) |
| DeepONet_PriorResidual | 2.0819 | 1.8506 | 5.3200 | — | 0.6089 | 0.6489 | `-0.0920` [-0.3511, 0.2043] **tie** | `+0.0330` [-0.1239, 0.1880] **tie** | n/a (0 strict events) |
| APHYNITY_Hybrid | 1.8681 | 1.8198 | 4.9637 | — | 0.2235 | 0.4121 | `+0.1218` [-0.0939, 0.4240] **tie** | `+0.0638` [-0.0879, 0.2336] **tie** | n/a (0 strict events) |
| Operator_ProbConserv | 2.4476 | 2.3807 | 5.9076 | — | 0.6127 | 0.5668 | `-0.4578` [-0.8541, -0.1733] **WIN** | `-0.4971` [-0.7053, -0.2704] **WIN** | n/a (0 strict events) |
| Localized_FNO | 2.1022 | 1.9162 | 4.9231 | — | 0.6393 | 0.4409 | `-0.1124` [-0.3735, 0.1693] **tie** | `-0.0326` [-0.2157, 0.1284] **tie** | n/a (0 strict events) |
| FNO1D | 2.1953 | 2.0267 | 5.2007 | — | 0.6424 | 0.3935 | `-0.2055` [-0.3977, 0.0602] **tie** | `-0.1430` [-0.2953, 0.0078] **tie** | n/a (0 strict events) |
| TCN_MultiTask | 2.0860 | 1.8947 | 6.0626 | — | 0.6410 | 0.4402 | `-0.0961` [-0.3694, 0.2045] **tie** | `-0.0110` [-0.2097, 0.1630] **tie** | n/a (0 strict events) |
| Abl_wo_SupportGate | 1.9214 | 1.8640 | 5.2083 | — | 0.6706 | 0.4341 | `+0.0684` [-0.0105, 0.1866] **tie** | `+0.0197` [-0.0441, 0.0977] **tie** | n/a (0 strict events) |
| Abl_wo_HystGate | 1.9800 | 1.9349 | 4.8975 | — | 0.5221 | 0.4311 | `+0.0098` [-0.1095, 0.1027] **tie** | `-0.0513` [-0.1338, 0.0189] **tie** | n/a (0 strict events) |
| Abl_wo_Warp | 1.9352 | 1.9217 | 5.4044 | — | 0.3100 | 0.4076 | `+0.0547` [-0.0687, 0.1559] **tie** | `-0.0381` [-0.1959, 0.0841] **tie** | n/a (0 strict events) |
| Abl_wo_Proto | 1.9405 | 1.8818 | 4.8190 | — | 0.2712 | 0.4388 | `+0.0494` [-0.0336, 0.1199] **tie** | `+0.0018` [-0.0847, 0.0743] **tie** | n/a (0 strict events) |
| Abl_wo_OrthoProj | 1.9779 | 1.8895 | 5.0012 | — | 0.5641 | 0.4304 | `+0.0119` [-0.1827, 0.2553] **tie** | `-0.0059` [-0.1249, 0.1144] **tie** | n/a (0 strict events) |
| Abl_wo_Physics | 3.0235 | 2.7008 | 4.8833 | — | 0.4884 | 0.4636 | `-1.0336` [-1.9469, -0.2659] **WIN** | `-0.8171` [-1.4934, -0.2313] **WIN** | n/a (0 strict events) |
| XGBHuber | 2.4572 | 2.3548 | 6.5183 | — | 0.5802 | 0.5435 | `-0.4673` [-0.9870, -0.0966] **WIN** | `-0.4712` [-0.8059, -0.2400] **WIN** | n/a (0 strict events) |
| Classical_1D_PDE | 2.8854 | 2.7044 | 6.8622 | — | 0.2412 | 0.4127 | `-0.8956` [-1.4098, -0.3512] **WIN** | `-0.8208` [-1.2881, -0.3914] **WIN** | n/a (0 strict events) |

### Nested Suite: `loco_europe` (tr=9626, va=2330, te=1253)
- Stage-1 zero-leakage manifest: `full_fit=384` lakes (all in `tr`, `0` in `va|te`); inner 4-fold fit sizes `[384, 384, 384, 384]`.
- `CoReNO_support_audit`: `{'train_mean_lambda': 0.9739, 'test_mean_lambda': 0.9618, 'test_mean_dM2': 1.715, 'test_mean_dM_radius': 1.296}`.

| Model | Tier-1 RMSE | All RMSE | Tier-2 zth MAE (m) | Strict Turn F1 | Winter Inv F1 | Strat F1 | Cluster CI vs CoReNO: Tier-1 | Cluster CI vs CoReNO: All RMSE | Cluster CI vs CoReNO: Turn F1 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| PurePhysics | 3.0404 | 2.2512 | 2.8237 | 0.4194 | 0.6217 | 0.8567 | `-0.1856` [-0.4427, 0.0710] **tie** | `+0.1004` [-0.0112, 0.2035] **tie** | `-0.0557` [-0.1455, 0.0000] **tie** |
| CoReNO | 2.8548 | 2.3516 | 2.5935 | 0.3636 | 0.6072 | 0.8129 | baseline | baseline | baseline |
| FNO_PriorResidual | 2.8358 | 2.6877 | 2.6034 | 0.4255 | 0.6026 | 0.8246 | `+0.0190` [-0.0963, 0.1192] **tie** | `-0.3361` [-0.4482, -0.2016] **WIN** | `-0.0619` [-0.0860, 0.0000] **tie** |
| TCN_PriorResidual | 2.7477 | 2.4381 | 2.5626 | 0.4167 | 0.6448 | 0.8175 | `+0.1071` [-0.0056, 0.2141] **tie** | `-0.0865` [-0.1439, -0.0223] **WIN** | `-0.0530` [-0.0860, 0.0000] **tie** |
| DeepONet_PriorResidual | 2.7355 | 2.4425 | 2.4157 | 0.3922 | 0.6154 | 0.8363 | `+0.1193` [-0.0107, 0.2114] **tie** | `-0.0909` [-0.1705, -0.0141] **WIN** | `-0.0285` [-0.0860, 0.0000] **tie** |
| APHYNITY_Hybrid | 2.8223 | 2.3063 | 2.3203 | 0.3600 | 0.4743 | 0.8651 | `+0.0325` [-0.0598, 0.1271] **tie** | `+0.0453` [-0.0090, 0.1003] **tie** | `+0.0036` [-0.0597, 0.0268] **tie** |
| Operator_ProbConserv | 2.8807 | 2.4308 | 2.5608 | 0.2286 | 0.5109 | 0.7478 | `-0.0259` [-0.1736, 0.1113] **tie** | `-0.0792` [-0.1634, 0.0076] **tie** | `+0.1351` [0.0000, 0.1386] **tie** |
| Localized_FNO | 2.8425 | 3.0562 | 2.9294 | 0.4898 | 0.4812 | 0.8049 | `+0.0123` [-0.1200, 0.1294] **tie** | `-0.7046` [-0.8275, -0.5460] **WIN** | `-0.1262` [-0.1818, 0.0000] **tie** |
| FNO1D | 2.8836 | 2.7173 | 2.6925 | 0.4255 | 0.4086 | 0.7931 | `-0.0288` [-0.1401, 0.0865] **tie** | `-0.3657` [-0.4368, -0.2786] **WIN** | `-0.0619` [-1.0000, 0.0000] **tie** |
| TCN_MultiTask | 2.9324 | 2.7954 | 2.5560 | 0.4000 | 0.6154 | 0.8016 | `-0.0776` [-0.2169, 0.0616] **tie** | `-0.4438` [-0.5359, -0.3297] **WIN** | `-0.0364` [-0.1429, 0.0000] **tie** |
| Abl_wo_SupportGate | 2.8835 | 2.3711 | 2.5623 | 0.4643 | 0.5865 | 0.8334 | `-0.0287` [-0.0796, 0.0106] **tie** | `-0.0195` [-0.0469, 0.0060] **tie** | `-0.1006` [-0.2667, 0.0000] **tie** |
| Abl_wo_HystGate | 2.9023 | 2.3945 | 2.6530 | 0.3667 | 0.6301 | 0.8293 | `-0.0475` [-0.1042, 0.0201] **tie** | `-0.0429` [-0.0735, -0.0110] **WIN** | `-0.0030` [-1.0000, 0.0493] **tie** |
| Abl_wo_Warp | 2.9325 | 2.3876 | 2.4696 | 0.3846 | 0.6334 | 0.8007 | `-0.0777` [-0.1543, 0.0058] **tie** | `-0.0360` [-0.0711, -0.0020] **WIN** | `-0.0210` [-0.1010, 0.0095] **tie** |
| Abl_wo_Proto | 2.9298 | 2.3275 | 2.5933 | 0.3673 | 0.5322 | 0.8222 | `-0.0750` [-0.1413, -0.0059] **WIN** | `+0.0241` [-0.0064, 0.0530] **tie** | `-0.0037` [-0.0909, 0.0268] **tie** |
| Abl_wo_OrthoProj | 2.8857 | 2.3408 | 2.6485 | 0.3556 | 0.6236 | 0.8060 | `-0.0309` [-0.1353, 0.1049] **tie** | `+0.0108` [-0.0243, 0.0525] **tie** | `+0.0081` [-0.0455, 0.0268] **tie** |
| Abl_wo_Physics | 2.7639 | 3.1250 | 2.7162 | 0.3860 | 0.4842 | 0.7569 | `+0.0909` [-0.1054, 0.2314] **tie** | `-0.7734` [-0.9127, -0.5990] **WIN** | `-0.0223` [-1.0000, 0.0308] **tie** |
| XGBHuber | 2.7265 | 2.2878 | 2.9544 | 0.3265 | 0.5815 | 0.8003 | `+0.1283` [-0.0903, 0.3586] **tie** | `+0.0638` [-0.0406, 0.1523] **tie** | `+0.0371` [-0.0160, 0.0544] **tie** |
| Classical_1D_PDE | 3.0935 | 2.2726 | 2.7916 | 0.3571 | 0.6258 | 0.8359 | `-0.2387` [-0.5183, 0.0254] **tie** | `+0.0790` [-0.0275, 0.1776] **tie** | `+0.0065` [-0.1000, 0.0192] **tie** |

## 4. Theorem Verification Diagnostics v2

The held-out front experiment uses 8,192 training and 4,096 independent test examples. Both heads receive identical field MSE and regime BCE. Peak ratio is the predicted-to-target mean peak gradient on structured examples. [Full theorem JSON](results/theorem_verification_report.json)

| Model | Field MSE | Front MAE | Peak ratio | Classifier risk | Classifier F1 | Field-threshold F1 |
|---|---:|---:|---:|---:|---:|---:|
| L2_baseline | 0.03833 | 0.06716 | 0.4666 | 0.2129 | 0.7849 | 0.2985 |
| OD_Head | 0.03799 | 0.05564 | 0.4095 | 0.2112 | 0.7865 | 0.4551 |

The OD head localized the front more accurately and had a lower peak-gradient ratio. The learned classifiers had nearly identical risks.

The shift sweep uses 36 held-out systems repeatedly across six shifts. Each neural model was fitted once with 900 updates. RMSE uses trapezoidal spatial weights. The physics amplitude and slope bounds are finite-sample suprema.

| Shift | Mean trust | Physics | CoReNO | No support gate | APHYNITY snapshot | FNO prior residual | TCN | C_H |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0000 | 0.9992 | 1.4560 | 1.1647 | 1.1637 | 1.1573 | 1.1989 | 1.4626 | 254.5730 |
| 0.5000 | 0.9841 | 1.3088 | 0.9742 | 0.9774 | 1.0584 | 1.1257 | 1.4750 | 282.4687 |
| 1.0000 | 0.9182 | 1.2620 | 0.9805 | 0.9931 | 1.0863 | 1.0691 | 1.7008 | 317.5331 |
| 1.8000 | 0.7314 | 1.2713 | 0.9635 | 0.9919 | 1.1436 | 1.0181 | 2.6443 | 352.7385 |
| 2.8000 | 0.5118 | 1.3397 | 1.0330 | 0.9820 | 1.1510 | 1.0521 | 4.6499 | 400.8922 |
| 4.0000 | 0.3317 | 1.3948 | 1.1575 | 1.0050 | 1.1658 | 1.1841 | 7.6134 | 380.2843 |

All 10,368 profile deviations satisfied the envelope. At shift 4 the no-gate fit had lower RMSE than CoReNO. Changing only the unobserved bottom heat source moved the target by RMSE 1.7293 with maximum gate change 0.0. The JSON includes system-level residual gains, distances and binned 95% intervals.

| Linear prior dimension | First-order optimism | Observed optimism | In-sample excess MSE | OOF excess MSE |
|---:|---:|---:|---:|---:|
| 4 | 0.0302 | 0.0459 | 0.00321 | 0.00288 |
| 16 | 0.1209 | 0.1582 | 0.00417 | 0.00225 |
| 48 | 0.3627 | 0.397 | 0.01963 | 0.00359 |
| 128 | 0.9673 | 1.2784 | 0.19104 | 0.00866 |
| 256 | 1.9346 | 4.3899 | 2.08128 | 0.15815 |

| Coarse PDE fusion experiment | Physics weight | Held-out fusion MSE |
|---|---:|---:|
| in_sample | 0.95435 | 2.93892 |
| inner_oof | 0.95094 | 2.95280 |
| independent | 0.95327 | 2.88002 |

The linear simulation was refreshed separately with unregularized least squares. The separate PDE experiment fits a scalar fusion weight with a frozen air-temperature branch. OOF increased held-out MSE slightly relative to the in-sample prior on this draw. At high dimension the linear simulation departs substantially from first-order optimism.

## 5. Automated Test Logs & Archival Provenance
- `tests/test_coreno_invariants.py`: PASS on local RTX 4060 ([test_coreno_invariants_v2.log](results/test_coreno_invariants_v2.log)) and remote RTX 5090 CUDA (head of [pdebench_causal_v2.log](results/pdebench_causal_v2.log)).
- `tests/test_lake_suite_locally.py`: PASS on local CPU/CUDA ([test_lake_suite_locally_v2.log](results/test_lake_suite_locally_v2.log)) and remote RTX 5090 CUDA (8 mock nested suites, deliberate leakage rejection, physical-depth quadrature, turnover cluster F1, exact `0.0e+00` symmetry invariance).
- Archival pre-fix files retained untouched for provenance: `results/local_3benchmarks_icml_report.json`, `results/icml2425_competitors_3bench_report.json`, `results/official_pdebench_icml_report.json`, `results/lake_v2/stage*.json`.
