# CoRe-NO v3.3: Conservation-Consistent Lagrangian-Pullback Neural Operators with Epistemic Risk Shrinkage

[![ICML 2026 Double-Blind PDF](https://img.shields.io/badge/Manuscript-ICML%202026%20XeLaTeX%20PDF-1D4ED8)](paper/main.pdf)
[![Tests](https://img.shields.io/badge/Unit%20Tests-25%2F25%20PASS-15803D)](results/pytest_v33_verification.log)
[![Consistency CI](https://img.shields.io/badge/Consistency%20CI-PASS-0F766E)](scripts/audit_paper_consistency.py)

Official code, verified v3.3 1D + 2D + geophysical attribution outputs (preserving archived v3.1/v3.2 reports untouched), 5-fold entity-isolation manifests, programmatic figure/table generators, automated consistency checks, and double-blind XeLaTeX manuscript source (**exact 8-page main body**, 18 pages total including Impact Statement, References, and Appendices) for **CoRe-NO v3.3** (*Conservation-Consistent Residual Neural Operator*).

<p align="center">
  <img src="paper/figures/fig1_coreno_framework.png" width="96%" alt="CoRe-NO v3.3 Methodological Framework">
</p>

## Key Algorithmic Innovations (v3.3)
1. **1D $C^1$ & 2D Piecewise-$C^1$ Lower-Triangular Pullback Operators (Theorems 1 & 4)**: Strictly monotonic $C^1$ rational-quadratic spline diffeomorphisms in 1D ($\Delta\phi \ge 0.15/n$, active-support depth masking for lakes, periodic Sobolev-damped readout $64\to 1024$) and a Knothe–Rosenblatt 2D piecewise-$C^1$ (bi-Lipschitz) lower-triangular spline homeomorphism $\Phi(x,y) = (\phi_x(x), \phi_y(y\mid x))$ ($\det D\Phi > 0$ a.e., closed-form sequential inverse `< 1e-12`, exact 2D conservation `< 1e-14` fp64 on both `32×32` and zero-shot `128×128`).
2. **Scale-Invariant Tangential-Normal Gauge Disentanglement (Proposition 1)**: Replaces biased raw residual-norm penalties with scale-matched cosine alignment $g_\varepsilon(r)$ plus weighted warp kinetic energy and unweighted adjacent finite-difference smoothness ($\langle r, \nabla_w g_0 \rangle_w \equiv 0$ as $\varepsilon\to 0^+$, verified `< 1e-13` at $\varepsilon=10^{-16}$; finite-$\varepsilon=10^{-8}$ radial derivative $2\varepsilon a^2/(D+\varepsilon)^2$).
3. **Pre-Saturation Centered Anchored Epinet + Minimax Shrinkage Gate (Theorem 2)**: $M=4$ subspace-masked probe heads augmented with frozen randomized-prior MLPs centered to zero mean in logit space prior to bounded $\tanh$ saturation ($\sum_{m=1}^4 \tilde{f}_m^{(0)} \equiv 0$, $\alpha_p = 0.04$ in 1D & 2D; exact zero prior shift in logit space and unsaturated linear limit, $O(\alpha_p)$ in general under saturation across distinct heads; deterministic non-collapsing `eval()` variance $v$) combined with Mahalanobis excess $[d_M-\tau_{\text{m}}\sqrt{\tau}]_+^2$ under validation-only calibration (strict $\gamma_1 > 0$, asymptotic fallback $\lambda_{\text{JS}} = O(d_M^{-2})$).
4. **Gauge-Consistent Orthogonal Conservation-Flux Decomposition (Theorem 3)**: Exact weighted projection $\langle P_0 h, 1\rangle_w \equiv 0$ (`1.11e-16` 1D / `< 1e-14` 2D fp64), unifying zero-drift closed PDEs ($F\equiv 0$) and open-flux warp mean coupling alongside exact analytical $H > 500\,\text{m}$ meter-depth lake quadrature (`4.16e-17` error).

Full derivations, audit proofs, limitations, and tables appear in [`ICML_CoReNO_v33_Master_Report.md`](ICML_CoReNO_v33_Master_Report.md) and [`paper/main.pdf`](paper/main.pdf).

---

## Headline Verified Results (v3.3 1D + 2D + Geophysical Suite)

| Benchmark Suite | CoRe-NO v3.3 (`ens3`) | Key Equal-Prior / External & Ablation Comparison | Audit & Statistical Status |
| :--- | :---: | :--- | :--- |
| **Official PDEBench `1D_DiffSorp` (`coarse64` / `native1024`)** | **`0.00891 / 0.00762`** (`-13.7%` at 1024 vs v3.2) · `nat1024: 0.00772 / 0.00618` | **100% significant sweep** over ALL external baselines (`DeepONet-PR 0.01002*`, `FNO-PR 0.01355*`, `FNO-PR-FineGrid 0.01546* [2.03×]`, `APHYNITY-FP 0.01411*`, `LocFNO-PR 0.01575*`), PLUS beats `CoReNO_CoarseInterp*`, `StaticDistGate*`, `wo_Warp*`, and `wo_OrthoProj*` on 1024 (`4/5` ablations `WIN*` on `native1024`) | `archive_intersection = 0` (reuses v3.2 1,840-IC partition disjoint from 3,840 v3 ICs); `tamper_max_diff = 0.0` |
| **Official PDEBench `1D_Burgers_OOD_Nu` (`coarse64` / `native1024`)** | **`0.14542 / 0.14671`** (`Mom 5.76e-7 / 1.13e-4`) · `nat1024: 0.14956 / 0.15080` | **100% significant sweep** over ALL external baselines, **reverses `Abl_wo_Action` on `coarse64`** (`-0.00281*`) and retains its `native1024` win (`-0.00283*`), plus dual-grid wins vs `wo_Warp*`, `wo_OrthoProj*` (`mom 0.0112`), and `native1024` `StaticDistGate*` | Honest caveat: `CoReNO_CoarseInterp` edges continuous readout by `0.00124–0.00130*` on shocks |
| **Official PDEBench 2D `2D_rdb` (`coarse32 -> 128×128`)** | **`0.02905 / 0.03010`** OOD-Joint (`Mom 3.07e-8 / 2.69e-8`) | **100% significant 128×128 sweep** vs ALL external 2D baselines (`FNO2D-PR 0.03225*`, `FNO2D-FineGrid 0.03261*`, `APHYNITY2D-FP 0.03232*`, `DeepONet2D-PR 0.03411*`, `PurePhysics2D 0.03519*`) & `CoReNO2D_CoarseInterp*` (`55,500×`–`176,100×` tighter 2D mass conservation!), beats `Abl2D_wo_Warp*` on **all 4 splits** and `Abl2D_wo_Action*` on OOD-Time/Joint | Dual-resolution SHA-256 IC dedup removes `919/1,000` duplicate-IC trajectories (`duplicate_t50_max_diff = 0.0` on native matches), retaining all `81` unique radii |
| **GlobalLakeBench-13K Complete 5-Fold + LOCO (Zero Missing Ablations)** | Stacked `2.1481°C` (#1 ext. Turn F1 `0.593/0.572`) · Europe `2.6805°C` (#1 ext. $z_{\text{th}}$ `2.437 m`, #1 Turn F1 `0.476`) · SouthHem `1.8494°C` (#1 ext. All `1.7910°C`) | Complete 13-model roster (`Abl_wo_Warp` & `Abl_wo_OrthoProj` on ALL 5 folds + 2 LOCO): cluster `WIN*` vs `Abl_wo_OrthoProj` stacked (`-0.0197°C*` T1 / `-0.0231°C*` All), `APHYNITY-FP*`, Europe All-Lake vs `FNO-PR` (`-0.1857°C*`), and SouthHem vs `Abl_wo_Action` (`-0.1146°C*` T1 & All) | Exact 13,209-group 5-fold partition (398 total / 207 T1 cells); `0` `hl_hylak_id` overlap; exact `H > 500 m` quadrature; 564,269 profile audits |
| **Local Synthetic Held-Out Suite (`Bench1–3`, `test_seed=902026`)** | **`1.8009`** (`v3: 1.7814`) · `1.6280` · `0.4212` (#1 learned-ext. ColF1 `0.770`) | `350/350` unique SHA-256 (reused from v3.2 & Stage-1 diagnostics); **Bench1 5/5 simultaneous Bonferroni ablation sweep** (`StaticDistGate*`, `FixedLambda1*`, `wo_Action*`, `wo_Warp*`, `wo_OrthoProj*`) + `APHYNITY-FP*` + `PurePhysics*`; Bench2 beats `StaticDistGate*`; Bench3 beats `FixedLambda1*` | Strict Bonferroni max-\|t\| simultaneous 95% CIs across all tasks, splits, and metrics |

---

## Quick Start & Full Reproducibility

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. One-Command Verification (25 Unit Tests + 5-Fold Lake v3.3 Stage 5 CIs + Master Report + 1D/2D Figures + LaTeX Tables + Consistency CI)
```bash
python reproduce_all.py --verify
```
To also recompile the double-blind ICML 2026 PDF (**exact 8-page main body**, 18 pages total with Impact Statement, References, and Appendices) via **XeLaTeX + BibTeX** (`paper/main.pdf`):
```bash
python reproduce_all.py --verify --paper
```

### 3. Reproducing Synthetic PDEs, Official PDEBench 1D & Official PDEBench 2D
```bash
python reproduce_all.py --retrain-local                        # 3-seed synthetic suite (Bench1-3)
python reproduce_all.py --pdebench "$PDEBENCH_1D"              # Official PDEBench 1D DiffSorp & Burgers (coarse64 + native1024)
python reproduce_all.py --pdebench-2d /path/to/2D_rdb_NA_NA.h5 # Official PDEBench 2D Shallow-Water (deduplicated)
```

### 4. Reproducing Full 5-Fold Entity-Isolated GlobalLakeBench-13K v3.3
All per-group evaluation CSVs (`results/lake_v2/nested_v33/605525371dffba91/per_group_*.csv`) and entity-isolation manifests are committed, so `python lake_benchmark_v2/stage5_cluster_bootstrap_v2.py --out_tag nested_v33` reproduces every 2.5° weather-cell cluster 95% CI out of the box without the raw lake database.
