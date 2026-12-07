# CoRe-NO v6.0: Dual Flux-Prior Screened $H(\mathrm{div})$-Wiener Conservative Neural Operators

[![ICML 2026 Double-Blind PDF](https://img.shields.io/badge/Manuscript-ICML%202026%20XeLaTeX%20PDF-1D4ED8)](paper/main.pdf)
[![Tests](https://img.shields.io/badge/Unit%20Tests-45%2F45%20PASS-15803D)](results/pytest_v60_verification.log)
[![Consistency CI](https://img.shields.io/badge/Zero--Drift%20CI-PASS-0F766E)](scripts/audit_paper_consistency.py)

Official code, fresh `fp64` verification of all six theorems, verified **v6.0** frozen blind 1D + Tri-2D + unified canonical-cache 7-fold geophysical + blind local PDE benchmark outputs (preserving archived v3/v3.1/v3.2/v3.3/v4.0/v5.0 reports untouched), 1:1 ICML print-scale vector figures ($\ge 8.0\,\text{pt}$), programmatic LaTeX table generators, automated zero-drift consistency CI, and strict double-blind XeLaTeX manuscript (**exact 8-page main body**, ZERO negative `\vspace`) for **CoRe-NO v6.0 (`SH-FNO` & `SH-Transolver`)**.

<p align="center">
  <img src="paper/figures/fig1_shno_paradigm.png" width="96%" alt="CoRe-NO v6.0 Dual Flux-Prior Screened H(div)-Wiener Paradigm">
</p>

## Key Algorithmic Innovations (v6.0)
1. **Single Unified SPD Variational Principle (Theorems 1–3)**: Solves one convex quadratic energy assimilating a decoupled state residual $r_\theta$, a finite-volume flux prior $J_\theta$, a causal physical prior $p$, and open source $S$ via a single sparse SPD screened elliptic system $\big(W(\Sigma_{\mathrm{eff}}+D_b)+D^\top D_s D\big)\psi^\star = W\Lambda_{\mathrm{loc}}r_\theta - D^\top(\Lambda_f J_\theta)$. Strictly recovers **ProbConserv** ($D_u,D_s\!\to\!\infty, J_\theta\!=\!0$, `5.23e-7` error), **Prior-ProbConserv** ($D_s\!\to\!\infty$), **CLAW-NO / Direct Flux** ($D_s\!\to\!0, \Lambda_f\!=\!I$), **MeanProj**, and **Prior Fallback** as exact limits, while enforcing exact weighted graph conservation ($\le 3.5\times 10^{-17}$ `fp64`) on 1D/2D periodic, Neumann, and holed domains.
2. **Combes–Thomas Exponential Mass-Teleportation Suppression (Theorem 2)**: Replaces ProbConserv's flat rank-1 global coupling with a finite dimensionless physical screening length $\kappa_e = \gamma_{\mathrm{mob}}\ell_e^2\bar{\Sigma}_{\mathrm{eff},e}$, yielding **`91.5×`** suppression in `fp64` and **`7×`–`1,771×`** suppression on real blind PDEs!
3. **Resolution-Independent Nyquist-Proof Fallback & $O(h^2)$ Continuum Limit (Theorems 4–5)**: Coupling $L^2$ prior precision $W D_u^{-1}$ with $H(\mathrm{div})$ flux mobility holds far-OOD residual norm flat at `1.00e-4` across $N=64,256,1024$ (where unscreened `Pure-H^-1` leaks `0.977` Nyquist noise and empirically collapses F1 to `0.000–0.047`), while converging at exact $O(h^2)$ (`[2.002, 2.000, 2.000, 2.000]`).
4. **Exact $O(N)$ Takahashi Posterior, Zalesak Admissibility, $O(1)$-Memory Adjoints, & Split Conformal (Theorem 6)**: Exact selected-inversion posterior diagonal (`2.13e-14` error, Loewner dominance $\Sigma_{\mathrm{post}}^{\mathrm{H(div)}} \preceq \Sigma_{\mathrm{post}}^{\mathrm{PC}} \preceq \Sigma_\theta$), Zalesak FCT convex limiting preserving strict positivity ($\min\rho \ge +0.96$ on compressible shocks where unconstrained `FluxFNO` crashes to `-53.30`), `fp64 gradcheck`-verified implicit adjoints, and distribution-free 90% split-conformal bands (`-28.5%` in `fp64` and up to `-93.9%` narrower on `2D_ConsVortex`).

Full proofs, derivations, honest Bayes-boundary limitations, and complete tables appear in [`ICML_CoReNO_v60_Master_Report.md`](ICML_CoReNO_v60_Master_Report.md) and [`paper/main.pdf`](paper/main.pdf).

---

## Headline Verified Results (Frozen CoRe-NO v6.0 Across 10 Benchmarks)

| Benchmark Suite | CoRe-NO v6.0 (`SH-FNO` / `SH-Transolver`, `ens3`) | Key Comparisons (`ProbConserv`, `FluxFNO`, `MeanProj`, `DiffeoFNO`, 4 Exact-Limit Ablations) | Audit & Statistical Status |
| :--- | :---: | :--- | :--- |
| **Official `1D_CFD` (10k shocks, $\rho>0$, `64→1024`)** | **`SH-FNO` `1.3445 / 1.4194`** · **`SH-Trans` `1.3438 / 1.4194`** ($\min\rho \ge +0.96$) | Beats `FNO-ProbConserv` (`-3.6%*` OOD-Init), `Prior-PC`, `MeanProj`, `DiffeoFNO`, `FNO/Trans-PR`, `APHYNITY`, `DeepONet`, & `FluxFNO` (**which crashes to $\min\rho=-53.30$**); **`739×`–`1,771×` lower teleportation** | `10,000` shocks, `tamper = 0.0`, 10k-resample paired 95% CIs |
| **Official `1D_Advection` ($\beta=0.4$, `64→1024`)** | **`SH-FNO` OOD-Init `0.0371`** (`7.3×` less telep.) · **`SH-Trans` `126×` less telep.** | `SH-FNO` sweeps ALL external baselines on OOD-Init (`FNO-PC -18.0%*`, `MeanProj -16.2%*`, `DiffeoFNO -9.5%*`, `FluxFNO -57.2%*`); `-45.2%` narrower ID conformal width vs `MeanProj`; caveat: `Transolver-PC` leads late horizon | `v3=v33=v40=v50=cross_burgers=0`, `tamper = 0.0` |
| **Official `1D_Burgers` & Open `1D_DiffSorp`** | **`SH-FNO/Trans` `3.5×`–`5.5×` less telep.** · `-46.3%` narrower ID W90 | Beats `FluxFNO` (`-56.4%*`) & `Abl_EpistemicOnly*` on Burgers; on `DiffSorp`, `Abl_PureHMinus1` collapses (`0.0715` ID, Thm 4), while misspecified-prior OOD illustrates Thm 3's Bayes boundary (`99%` cov. vs `7%` for `EpistemicOnly`) | Brand-new blind splits (`seed=202607`), `0` archive overlap |
| **Official `2D_rdb` Shallow-Water (`32²→128²`, $h>0$)** | **`SH-Trans2D` `#1/17` on ALL 3 OOD splits (`0.01557 / 0.02880 / 0.02696`)** | **16/16 paired 95% `WIN*` sweep on ALL 3 OOD splits** (`Trans2D-PC -12.7%*`, `FluxFNO2D -30.1%*`, `DiffeoFNO2D -38.0%*`); `SH-FNO2D` leads ID (`0.01501`) with **`149×` lower teleportation** | Dedup `81` unique radii, `tamper = 0.0`, $\min h \ge 0.384$ |
| **Large-Sample Periodic `2D_ConsVortex` (1,350 traj.)** | **`SH-FNO2D` OOD-Joint `0.07411`** (`1.6e-10` mass err) · **`SH-Trans2D` `-93.9%` W90** | `SH-FNO2D` beats `FNO2D-PC` (`-8.6%*`, `0.933` vs `0.657` cov.), `Prior-PC`, `MeanProj`, `FluxFNO2D`, `FNO2D-PR`, `HomogMob2D` (`-28.4%*` ID); `SH-Trans2D` cuts OOD-Time `-15.0%*` & width `3.313 → 0.203` vs `Trans2D-PC` | `1,350` unique 128² trajectories, solver drift `5.6e-17` |
| **Open 2-Ch `2D_diffreact` (Fixed Absolute Clock)** | **`SH-FNO2D` `0.05082 / 0.05056`** · **`SH-Trans2D` `0.05113 / 0.05085`** | Both beat unconstrained `FNO2D-PR`, `Transolver2D-PR`, `APHYNITY2D`, `DeepONet2D`, `PurePhysics2D` on ID/OOD-Init (`0.896–0.899` cov.) and cut OOD-Joint width `-44.5%` vs `Abl_PureHMinus1_2D` | `1,000` unique spirals, monotone clock $t_{\mathrm{early}}\!\in\![0.4,2.5], t_{\mathrm{late}}\!\in\![2.9,5.0]$ |
| **`GlobalLakeBench-13K` Unified-Cache (15 Models)** | **`SH-Transolver` `#1/15` 5-Fold All-Lake (`2.0659°C`)** · **`2.1216°C` T1** · **`2.3384°C` EU** | Cluster-significant 95% `WIN*` vs `FNO-PR`, `LocFNO`, `DiffeoFNO`, `APHYNITY`, `XGBHuber`, & **4/4 ablations** on 5-fold OOF; crushes all neural baselines on `loco_europe` (`Trans-PR -0.379°C*`, `FNO-PR -0.315°C*`, `TCN-PR -0.170°C*`) & beats `TCN-PR` (`-0.150°C*`) on `loco_southhem` | 4-file SHA-256 identical Stage-1 cache across all 7 folds, `0` `hl_hylak_id` overlap, 2.5° cluster CIs |
| **Blind Local Synthetic PDEs (`test_seed=202606`)** | **`SH-FNO` beats all baselines on 3/3 Fresh ID** · **`SH-Trans` `#1` Bench1 EvF1 (`0.729`)** | Empirically confirms Thm. 4 (`Abl_PureHMinus1` collapses F1 to `0.000–0.047` & explodes past `PurePhysics` on Bench2–3) and Thm. 3's misspecified-prior OOD boundary (`0.98–1.00` cov. vs `12.6%–20.1%` for `EpistemicOnly`) | `prior_hash_counts={100,100,100}`, `v33=v40=v50=0`, Bonferroni max-\|t\| CIs |

---

## Quick Start & One-Command Reproducibility

```bash
pip install -r requirements.txt
python reproduce_all.py --verify          # 45/45 pytest + 6 fp64 theorems + 7-fold Lake Stage 5 CIs + Master Report + 1:1 figures + 7 LaTeX tables + zero-drift CI
python reproduce_all.py --verify --paper  # Also recompile exact 8-page double-blind paper/main.pdf via XeLaTeX + BibTeX
```
