# CoRe-NO v5.0: Hodge–Transport Conservative Flux Neural Operators with Spatially-Resolved Minimax Trust Fields

[![ICML 2026 Double-Blind PDF](https://img.shields.io/badge/Manuscript-ICML%202026%20XeLaTeX%20PDF-1D4ED8)](paper/main.pdf)
[![Tests](https://img.shields.io/badge/Unit%20Tests-34%2F34%20PASS-15803D)](results/pytest_v50_verification.log)
[![Consistency CI](https://img.shields.io/badge/Zero--Drift%20CI-PASS-0F766E)](scripts/audit_paper_consistency.py)

Official code, fresh `fp64` theorem verification, verified **v5.0** unexposed blind 1D + Dual Spatiotemporal 2D + unified canonical-cache 5-fold + LOCO geophysical attribution outputs (preserving archived v3/v3.1/v3.2/v3.3/v4.0 reports untouched), 1:1 ICML print-scale vector figures ($\ge 8.0\,\text{pt}$), programmatic LaTeX table generators, automated zero-drift consistency CI, and double-blind XeLaTeX manuscript (**exact 8-page main body**, ZERO negative `\vspace`, 20 pages total) for **CoRe-NO v5.0**.

<p align="center">
  <img src="paper/figures/fig1_coreno_framework.png" width="96%" alt="CoRe-NO v5.0 Hodge-Transport Conservative Flux Framework">
</p>

## Key Algorithmic Innovations (v5.0)
1. **Resolving the Conservation–Adaptivity Paradox via Hodge–Transport Conservative Flux (Theorem 1 & Proposition 1)**: Lifts both diffeomorphic front displacement ($p\circ\Phi_0 - p$, via 1D/$S^1$ rational-quadratic spline and 2D cell-centered global $C^1$ Fritsch–Carlson PCHIP lower-triangular diffeomorphisms) and pure canonical-frame residuals $\bar{r}$ into discrete interface fluxes via exact Hodge–Neumann / periodic solvers $\mathcal{H}$ ($O(N)$ 1D; exact orthonormal 2D DCT-II/FFT). Applying $u = p + \mathrm{div}_w(\Lambda_{\mathrm{face}}\mathbf{J}_{\mathrm{tot}}) + \Lambda_{\mathrm{cell}}S_{\mathrm{open}}$ enforces exact conservation ($\le 5.6\times 10^{-17}$ 1D / $6.1\times 10^{-18}$ 2D `fp64`) for **arbitrary** nonlinear spatial trust fields $\Lambda_{\mathrm{face}}(s,x)\in[0,1]$ with zero expressivity loss ($\le 1.9\times 10^{-14}$), exact constant preservation ($0.0$), and exact discrete $H^{-1}$ Sobolev inner-product orthogonality ($1.08\times 10^{-19}$ error).
2. **Post-Saturation Zero-Bias Anchored Epinet (Theorem 2)**: Moves centered $M=4$ frozen randomized-prior probes ($\sum_m \tilde{f}_m^{(0)}\equiv 0$) *after* $\tanh$ saturation, eliminating prior mean bias identically across 0–100% saturation (`2.43e-1` in v3/v4 $\to$ **`3.55e-15`** in v5.0) while preserving deterministic non-collapsing `eval()` flux variance.
3. **Spatially-Resolved Minimax Conservative Flux Trust (Theorem 3)**: Proves interface-wise trust $\Lambda_{\mathrm{face}}^*(s,x)$ strictly dominates optimal global scalar shrinkage $g^*(x)$ by an exact harmonic-mean concavity gap (`-55.11%` worst-case risk on heterogeneous shocks, `1.39e-17` identity error), stabilized against flux zero-crossing dips by a Rayleigh-scaled Sobolev analytic envelope.
4. **Smooth $C^1/H^2$ Super-Resolution Conservation & Uniform Far-OOD Fallback (Theorem 4)**: Preserves `< 1e-16` conservation across $64\to 1024$ and $32^2\to 128^2$ super-resolution alongside uniform $O(d_M^{-2})$ fallback to $p$ for every $\gamma_1 > 0$.

Full derivations, audit logs, limitations, and tables appear in [`ICML_CoReNO_v50_Master_Report.md`](ICML_CoReNO_v50_Master_Report.md) and [`paper/main.pdf`](paper/main.pdf).

---

## Headline Verified Results (Frozen CoRe-NO v5.0 Across 9 Benchmarks)

| Benchmark Suite | CoRe-NO v5.0 (`ens3`) | Key Equal-Constraint (`+MeanProj`), Registration (`DiffeoFNO`), SOTA (`Transolver`) & 6 Isolated Ablations | Audit & Statistical Status |
| :--- | :---: | :--- | :--- |
| **Official `1D_Advection` ($\beta=0.4$, `64→1024`, Closed)** | **ID `0.00957`** · **OOD-Joint `0.2865`** (`Mom 6.3e-8`) | **10/10 external sweep on ID** (`FNO+MP -29.2%*`, `Transolver+MP -67.5%*`, `DiffeoFNO*`) + **8/10 external & 4/6 ablation `WIN*` on OOD-Joint** (`FNO+MP -10.3%*`, `DiffeoFNO -6.3%*`, `GlobalScalarGate*`, `wo_Warp*`); caveat: `Transolver+MP` leads late horizon | `10,000/10,000` SHA-256 unique waves, `tamper = 0.0`, 10k-resample paired 95% CIs |
| **Blind Official `1D_DiffSorp` (`64→1024`, Open)** | **ID `0.00070`** · **OOD-Joint `0.00553`** (`-33.4%` vs v4.0) | Beats **6/7 external baselines** (`Transolver -18.1%*`, `FNO -22.1%*`, `LocFNO -27.1%*`, `APHYNITY -24.1%*`, `DeepONet -10.7%*`) + `CoarseInterp*`, `StateMeanProj*`, `StaticDistGate*`, `wo_CosAlign*`; ungated `DiffeoFNO` edges smooth DiffSorp | Brand-new blind split: `v3=v33=v40=0`, `tamper = 0.0` |
| **Blind Official `1D_Burgers_OOD_Nu` (`64→1024`, Closed)** | **ID `0.02599`** · **OOD-$\nu$ `0.2412`** (`Mom 4.9e-7`, `500×` tighter vs v4.0) | **9/10 external `WIN*` on ID** (`FNO+MP*`, `Transolver+MP -33.5%*`) + beats `FNO+MP -5.7%*`, `FNO/LocFNO/APHYNITY*`, `StateMeanProj*`, `FixedLambda1*` on OOD-$\nu$; caveat: `PurePhysics`/`Transolver`/`DiffeoFNO` lead $\nu=0.001$ RMSE | Brand-new blind split: `v3=v33=v40=0`, `tamper = 0.0` |
| **Official `2D_rdb` Shallow-Water (`32²→128²`, Closed)** | **ID `0.01472`** · **OOD-Init `0.01463`** (`#1/17`, `Mom 2.6e-9`) | **9/9 external sweep on BOTH ID & OOD-Init** (`CoarseInterp -22.3%*`, `DiffeoFNO2D -15.1%*`, `Transolver2D+MP -13.5%*`, `FNO2D+MP -28.6%*`) + **5/6 ablations `WIN*`** (`Quiet128 -23.6%` vs `GlobalScalarGate`); safe contraction below `PurePhysics2D` on late reflection `OOD-Time/Joint` where `DiffeoFNO2D` diverges | Dedup `1,000 → 81` unique radii (`dup_t50 = 0.0`), `tamper = 0.0`, `729K` params (`2.4×` leaner than FNO2D) |
| **Official `2D_diffreact` Spirals (`32²→128²`, 2-Ch Open)** | **`CoarseInterp`: `#1/15` ID `0.04963` / OOD-Init `0.04998`** · `CoReNO2D` `0.12548` OOD-Joint | Native $32^2$ / bilinear `CoarseInterp` ranks `#1` on ID & OOD-Init and beats `FNO2D/APHYNITY2D/DiffeoFNO2D/DeepONet2D` on OOD-Joint (`0.10765`); full `CoReNO2D` beats `GlobalScalarGate*`, `StateMeanProj*`, `wo_Warp*` on OOD-Joint while exposing piecewise-constant prior staircase trade-off | `1,000/1,000` unique 2-ch spirals, `tamper = 0.0` |
| **`GlobalLakeBench-13K` Unified Canonical-Cache (16 Models)** | **Europe All-Lake `2.2112°C` (`#1/16`, 13/13 `WIN*`!)** · Europe T1 `2.7102°C` · 5-Fold T3A F1 `0.589` (`#1` ext.) | **13/13 cluster-significant 95% `WIN*` sweep of ALL 7 learned baselines AND ALL 6/6 single-switch ablations on continent-out Europe All-Lake RMSE** (`Transolver -0.403°C*`, `DiffeoFNO -0.369°C*`, `FNO -0.351°C*`, `GlobalScalarGate -0.163°C*`, `StateMeanProj -0.157°C*`) — only learned model beating `PurePhysics` (`2.2580°C`); conservative flux shrinkage trades `+0.075°C` on ID 5-fold Tier-1 | SHA-256 bit-identical Stage-1 OOF cache across all 7 folds; `0` `hl_hylak_id` overlap; 2.5° weather-cell cluster CIs |
| **Blind Local Synthetic PDEs (`Bench1–3`, `test_seed=202605`)** | **Bench1 `1.5921` (`ColF1 0.772 / EvF1 0.640`)** · Bench2 `1.7115` · Bench3 `0.4442` (`#1` learned ColF1 `0.680`) | **7/7 Bonferroni simultaneous 95% `WIN*` external sweep on Bench1** (`-16.5%` to `-45.9%*`, curing v4.0's `0.009/0.000` event collapse); **3/3 wins vs `Abl_StateMeanProj`** across Bench1–3 on RMSE, ColF1 & EvF1; caveat: unconstrained baselines lead Bench2/3 RMSE | `350/350` unique SHA-256; `v33_overlap = 0`, `v40_overlap = 0`; Bonferroni max-\|t\| simultaneous CIs |

---

## Quick Start & One-Command Reproducibility

```bash
pip install -r requirements.txt
python reproduce_all.py --verify          # 34/34 pytest + fp64 theorems + 7-fold Lake Stage 5 CIs + Master Report + 1:1 figures + 8 LaTeX tables + zero-drift CI
python reproduce_all.py --verify --paper  # Also recompile exact 8-page double-blind paper/main.pdf via XeLaTeX + BibTeX
```
