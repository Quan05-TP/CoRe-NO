# CoRe-NO v4.0: Conservation-Consistent Lagrangian-Pullback Neural Operators with Epistemic Risk Shrinkage

[![ICML 2026 Double-Blind PDF](https://img.shields.io/badge/Manuscript-ICML%202026%20XeLaTeX%20PDF-1D4ED8)](paper/main.pdf)
[![Tests](https://img.shields.io/badge/Unit%20Tests-27%2F27%20PASS-15803D)](results/pytest_v40_verification.log)
[![Consistency CI](https://img.shields.io/badge/Consistency%20CI-166%2F166%20PASS-0F766E)](scripts/audit_paper_consistency.py)

Official code, verified **v4.0** unexposed blind 1D + Dual-2D + single-host unified-cache 5-fold geophysical attribution outputs (preserving archived v3/v3.1/v3.2/v3.3 reports untouched), entity-isolation manifests, programmatic figure/table generators, automated zero-drift consistency CI, and double-blind XeLaTeX manuscript source (**exact 8-page main body**, 20 pages total including Impact Statement, References, and Appendices) for **CoRe-NO v4.0** (*Conservation-Consistent Residual Neural Operator*).

<p align="center">
  <img src="paper/figures/fig1_coreno_framework.png" width="96%" alt="CoRe-NO v4.0 Methodological Framework">
</p>

## Key Algorithmic Innovations (v4.0)
1. **1D $C^1$ & 2D Global $C^1$ Monotone PCHIP Lower-Triangular Pullback Operators (Theorems 1 & 4, Proposition 2)**: Strictly monotonic $C^1$ rational-quadratic spline diffeomorphisms in 1D ($\Delta\phi \ge 0.15/n$, active-support depth masking on lakes, regularized warp head, Sobolev-damped $64\to 1024$ readout) and a **global $C^1$ monotone Fritsch–Carlson PCHIP lower-triangular diffeomorphism** $\Phi(x,y) = (\phi_x(x), \phi_y(y\mid x))$ in 2D (continuous $\partial_x\phi_y$ across every interior control seam `< 1e-5`, zero cubic overshoot, $\det D\Phi > 0$ *everywhere*, closed-form sequential inverse `< 1e-12`, symmetric support-envelope contraction $w_{\text{env}} = \exp(-\frac{1}{2}[d_M-\tau_{\text{m}}\sqrt{\tau}]_+^2)$ preserving $\Phi_0^{-1}\circ\Phi_0=\mathrm{id}$ identically, and **active 4×4 Sobolev-damped 2D continuous Fourier refinement**).
2. **Canonical-Hybrid Trunks (7.5× Leaner 2D Footprint)**: Pure canonical 1D `[DepthFNOBlock(K=12, local diff), PointwiseFFN, DepthFNOBlock]` with smooth Fourier depth coordinates and lean 2D `[PhysicsAttention2D(24), DepthFNO2D(K=4, Laplacian), PhysicsAttention2D(24)]` (**238K params vs. 1.78M FNO2D**).
3. **Scale-Invariant Tangential-Normal Gauge Disentanglement (Proposition 1)**: Replaces biased raw residual-norm penalties with scale-matched cosine alignment $g_\varepsilon(r)$ plus weighted warp energy and $0.50\times$ smoothness ($\langle r, \nabla_w g_0 \rangle_w \equiv 0$ as $\varepsilon\to 0^+$, verified `< 1e-13` at $\varepsilon=10^{-16}$), delivering statistically significant wins over `Abl_wo_Action` across **six independent benchmarks**.
4. **Pre-Saturation Centered Excess-Variance Epinet Gate (Theorem 2)**: $M=4$ subspace-masked probe heads with logit-centered frozen randomized-prior MLPs ($\sum_{m=1}^4 \tilde{f}_m^{(0)} \equiv 0$, $\alpha_p = 0.04$) gated on training-baseline **excess epistemic variance** $v_+ = [v - \eta_v v_{\text{tr,med}}]_+$ plus Mahalanobis excess under validation-only calibration (strict $\gamma_1 > 0$, asymptotic fallback $\lambda_{\text{JS}} = O(d_M^{-2})$).
5. **Gauge-Consistent Orthogonal Conservation-Flux Decomposition (Theorem 3)**: Exact weighted projection $\langle P_0 h, 1\rangle_w \equiv 0$ (`1.11e-16` 1D / `< 1e-14` 1- and 2-channel 2D fp64), unifying zero-drift closed PDEs ($F\equiv 0$) and open-flux warp mean coupling alongside exact analytical $H > 500\,\text{m}$ meter-depth lake quadrature (`4.16e-17` error).

Full derivations, audit proofs, limitations, and tables appear in [`ICML_CoReNO_v40_Master_Report.md`](ICML_CoReNO_v40_Master_Report.md) and [`paper/main.pdf`](paper/main.pdf).

---

## Headline Verified Results (v4.0 Unexposed Blind 1D + Dual-2D + Unified-Cache Lake Suite)

| Benchmark Suite | CoRe-NO v4.0 (`ens3`) | Key Equal-Prior / External (incl. ICML'24 `Transolver-PR`) & Ablation Comparison | Audit & Statistical Status |
| :--- | :---: | :--- | :--- |
| **Unexposed Blind Official `1D_DiffSorp` (`coarse64` / `native1024`)** | **`0.00954 / 0.00830`** · `nat1024: 0.00776 / 0.00637` | **100% significant sweep** over EVERY external baseline on BOTH modes (`Transolver-PR -46.0%/-68.4%*`, `FNO-PR -40.7%/-61.8%*`, `FNO-FineGrid -49.3%/-67.7%*`, `LocFNO-PR -53.3%/-69.2%*`, `APHYNITY-FP -43.0%/-60.5%*`, `DeepONet-PR -22.7%/-13.0%*`), plus `CoReNO_CoarseInterp*` & **4/5 ablations `WIN*` on `native1024`** (`wo_Warp -0.00087*`) | Brand-new blind split (`split_seed=202604`): `v3_int = 0`, `v33_int = 0`, `tamper = 0.0`; active `gamma = [1.0, 0.04]` on all 6 seeds; note bundled DiffSorp ICs are spatially constant |
| **Unexposed Blind Official `1D_Burgers_OOD_Nu` (`coarse64` / `native1024`)** | **`0.2372 / 0.2382`** · `nat1024: 0.2357 / 0.2368` (`Mom 5.3e-7 / 2.4e-4`) | **4/5 ablation `WIN*` on BOTH modes** (`StaticGate*`, `wo_Action*`, `wo_OrthoProj*` both; `wo_Warp*` `coarse64`; `FixedLambda1*` `native1024`), beats `Transolver-PR` (`-20%/-22%*`), `44×–164×` tighter 1024 conservation vs FNO/Transolver/APHYNITY/wo\_Ortho | Brand-new blind split (`v3_int = 0, v33_int = 0`); caveat: `PurePhysics`/`DeepONet-PR` edge 10× OOD-$\nu$ while CoRe-NO cuts ID 30–37% |
| **Official 2D Elliptic `2D_darcy` (`coarse32 -> 128×128`, 9,955 unique)** | **ID `0.00780`** · **OOD-Tail `0.01986`** (`238K` params, `7.5×` leaner than FNO2D) | **100% significant ID sweep** vs EVERY external 2D baseline (`-19.2%` to `-23.9%*` vs `FNO2D`, `APHYNITY2D`, `DeepONet2D`, `Transolver2D`) & **#1 external OOD-Tail mean**, beating `FNO2D*`, `APHYNITY2D*`, `CoarseInterp*`, `StaticGate*`, `wo_Action*`, `wo_OrthoProj*` (caveat: worse worst-decile CVaR10 `0.09907` vs `Transolver2D 0.08857`, `DeepONet2D 0.08864`, `FNO2D 0.09598`) | SHA-256 dedup `10,000 → 9,955` unique fields; active Epinet `gamma = [1.0, 0.04]` (3/3 seeds, `eta_v=0`) & active Fourier head `cont_gate = +0.30–0.41` |
| **Official 2D Shallow-Water `2D_rdb` (`coarse32 -> 128×128`, 81 unique)** | **`0.02860 / 0.02995`** OOD-Joint (`128 Mom 2.41e-8`) | **`24,000×–181,400×` tighter 2D mass conservation**, beats `FNO2D*`, `FNO2D-FineGrid*`, `APHYNITY2D*`, `DeepONet2D*`, `CoarseInterp*`, `FixedLambda1*` on OOD-Joint & `wo_Warp*` on ID/OOD-Init; caveat: `Transolver2D`/`wo_Warp` lead late-time extrapolation | Dual-res SHA-256 dedup removes `919/1,000` duplicates (`duplicate_t50_max_diff = 0.0`); active `cont_gate = +0.12–0.13` |
| **GlobalLakeBench-13K Single-Host Unified-Cache 5-Fold + LOCO (14 Models)** | **Europe `2.6139°C` (#1 ext.)** · Stacked `2.1428°C` (#1 ext. Turn F1 `0.602/0.582`) · SouthHem `1.9413°C` | **Cluster-significant `WIN*` on pre-specified primary contrast (`loco_europe` vs `FNO-PR`) on BOTH `ens3` (`-0.0941°C*`, `55.4%` win) & `s13` (`-0.1729°C*`, `62.8%`)**, beats ALL 8 external baselines on Europe (`TCN*`, `LocFNO*`, `DeepONet*`, `Transolver`, `APHYNITY`) & cuts `Abl_wo_Warp` `-0.1022°C`; beats `Abl_wo_OrthoProj*` stacked | 100% single-host unified Stage-1 OOF cache across ALL 7 suites; 14 models, 0 missing cells; `0` `hl_hylak_id` overlap; 564,269 profile audits |
| **Unexposed Blind Local Synthetic Suite (`Bench1–3`, `test_seed=202604`)** | **Bench1 `1.7615` (#1/12)** · Bench2 `1.6019` · Bench3 `0.4222` (#1 learned-ext. ColF1 `0.718`) | Brand-new `v33_fresh_overlap = 0`; **Bench1 #1 OOD RMSE across all 12 models** (`Transolver-PR*`, `APHYNITY-FP*`, `StaticGate*`, `wo_Action*`, `wo_Warp*`); **Bench2 4/5 Bonferroni ablation `WIN*`**; **3/3 Bonferroni `WIN*` vs `Abl_wo_Action`** (note sign varies by seed on Bench1) | `350/350` unique SHA-256; strict Bonferroni simultaneous max-\|t\| 95% CIs across all tasks & splits |

---

## Quick Start & Full Reproducibility

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. One-Command Verification (27 Unit Tests + Unified-Cache 5-Fold Lake v4.0 Stage 5 CIs + Master Report + 1D/Dual-2D Figures + LaTeX Tables + 166-Check Consistency CI)
```bash
python reproduce_all.py --verify
```
To also recompile the double-blind ICML 2026 PDF (**exact 8-page main body**, 20 pages total with Impact Statement, References, and Appendices) via **XeLaTeX + BibTeX** (`paper/main.pdf`):
```bash
python reproduce_all.py --verify --paper
```

### 3. Reproducing Unexposed Blind Synthetic PDEs, Official 1D & Official Dual-2D PDEBench
```bash
python reproduce_all.py --retrain-local                                               # Unexposed blind synthetic suite (Bench1-3, test_seed=202604)
python reproduce_all.py --pdebench "$PDEBENCH_1D"                                     # Unexposed blind 1D DiffSorp & Burgers (v3_int=0, v33_int=0)
python reproduce_all.py --pdebench-2d-rdb 2D_rdb_NA_NA.h5 --pdebench-2d-darcy 2D_DarcyFlow_beta1.0_Train.hdf5
```

### 4. Reproducing Single-Host Unified-Cache GlobalLakeBench-13K v4.0
All per-group evaluation CSVs (`results/lake_v2/nested_v40/605525371dffba91/per_group_*.csv`) and entity-isolation manifests are committed, so `python lake_benchmark_v2/stage5_cluster_bootstrap_v2.py --out_tag nested_v40` reproduces every 2.5° weather-cell cluster 95% CI directly without the raw lake database.
