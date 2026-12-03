# CoRe-NO v3.2: Conservation-Consistent Lagrangian-Pullback Neural Operators with Epistemic Risk Shrinkage

[![ICML 2026 Double-Blind PDF](https://img.shields.io/badge/Manuscript-ICML%202026%20XeLaTeX%20PDF-1D4ED8)](paper/main.pdf)
[![Tests](https://img.shields.io/badge/Unit%20Tests-22%2F22%20PASS-15803D)](results/pytest_v32_verification.log)
[![Zero Leakage](https://img.shields.io/badge/Audit-Causal%20Tamper%200.0%20%7C%205--Fold%20Entity%20Overlap%200-0F766E)](ICML_CoReNO_v32_Master_Report.md)

Official code, verified v3.2 confirmatory attribution outputs (plus archival v3.1 sweeps), 5-fold entity-isolation manifests, programmatic figure/table generators, and XeLaTeX double-blind manuscript source for **CoRe-NO v3.2** (*Conservation-Consistent Residual Neural Operator*).

<p align="center">
  <img src="paper/figures/fig1_coreno_framework.png" width="96%" alt="CoRe-NO v3.2 Methodological Framework">
</p>

## Key Algorithmic Components
1. **Lagrangian-Pullback Spectral-Continuous Operator (Theorem 1)**: Strictly monotonic $C^1$ rational-quadratic spline diffeomorphism ($\Delta\phi \ge 0.15/n$ stored in fp32/fp64 under `bf16` training) with analytic inverse, 3-layer `DepthFNOBlock` ($K = \min(12, \lfloor N_z/2\rfloor)$) + per-channel 2nd-order local differences, $M=4$ independently channel-masked residual probes, continuous warped Fourier & front-prototype readout supporting arbitrary query grids ($64 \to 1024$ zero-shot output-grid evaluation), and a minimal-action regularizer ($\lambda_{\text{act}} = 0.015$).
2. **Decision-Theoretic Minimax Scalar Shrinkage Gate (Theorem 2)**: Combines 4-probe epistemic variance $v_{\text{epist}}(x)$ and training-fold regularized Mahalanobis excess $[d_M(x)-\sqrt{\tau}]_+^2$ under validation-only Theorem-2-safe $5\times 4$ tail-aware calibration ($\gamma_0 \ge 0, \gamma_1 > 0$ strictly), guaranteeing asymptotic far-OOD fallback $\lambda_{\text{JS}} = O(d_M^{-2})$ to the physical prior.
3. **Gauge-Consistent Orthogonal Conservation-Flux Decomposition (Theorem 3)**: Exact weighted zero-moment projection $\langle P_0 h, 1\rangle_w \equiv 0$ (`1.11e-16` closed / `1.39e-16` open in fp64), unifying zero-drift closed PDEs ($F \equiv 0$) and bounded open-flux systems ($F = M\tanh((b+\delta)/M)$), learnable collapse amplitude floor $a_{\text{floor}}$, task-gated inversion channel, and exact analytical meter-depth quadrature including exact $H > 500\,\text{m}$ boundary tail weights (`4.16e-17` error) for log-depth lake profiles.

Full proofs, exact assumptions, counterexamples, and falsifiable boundaries are in [`THEORY_AND_DESIGN.md`](THEORY_AND_DESIGN.md), [`ICML_CoReNO_v32_Master_Report.md`](ICML_CoReNO_v32_Master_Report.md), and the compiled double-blind ICML 2026 manuscript [`paper/main.pdf`](paper/main.pdf).

---

## Headline Verified Results (v3.2 Confirmatory Attribution)

| Benchmark Suite | CoRe-NO v3.2 (`ens3`) | Key Equal-Prior / External & Ablation Comparison | Statistical / Audit Status |
| :--- | :---: | :--- | :--- |
| **Official PDEBench `1D_DiffSorp` (`coarse64`, Pure 64-Only IC)** | `ID 0.0050/0.0033` · `OOD-Init 0.0064/0.0050` · **`OOD-Joint 0.0100/0.0088`** | **100% significant clean sweep** over ALL external baselines on BOTH 64 & 1024 nodes: beats `DeepONet-PR` (`0.0112/0.0100*`), `FNO-PR` (`0.0145/0.0136*`), `FNO-PR-FineGrid` (`0.0155*`), `APHYNITY-FP` (`0.0150/0.0141*`), `Abl_StaticDistGate` (`0.0112/0.0102*`), and `CoReNO_CoarseInterp` (1024) across all 3 OOD splits | `archive_intersection = 0` (3,840 v3 ICs excluded); `tamper_max_diff = 0.0`; 10,000-resample paired 64 & 1024 CIs |
| **Official PDEBench `1D_Burgers_OOD_Nu` (`coarse64` / `native1024`)** | **`0.1463 / 0.1476`** (`nat1024: 0.1514 / 0.1526`); `Mom = 0.0000` (64) | **100% significant clean sweep** over ALL external baselines on BOTH 64 & 1024 nodes (`APHYNITY-FP 0.1613/0.1600*`, `LocFNO-PR 0.1637/0.1621*`, `FNO-PR-FineGrid 0.1643*`, `DeepONet-PR 0.2157/0.2151*`), PLUS significant dual-grid wins over `Abl_StaticDistGate` (`-0.0070*`), `Abl_FixedLambda1` (`-0.0032*`), `Abl_wo_Warp`, `Abl_wo_OrthoProj`, and `Abl_wo_Action` (`native1024 -0.0029*`) | Honest caveat: `CoReNO_CoarseInterp` edges continuous readout by `0.0013` on unresolved shocks (reversing DiffSorp) |
| **GlobalLakeBench-13K Full 5-Fold Stacked OOF (`all_outer_folds`)** | `2.1442°C` Tier-1 · `1.543 m` $z_{\text{th}}$ · **`0.590 / 0.569` Turn F1 (#1 external)** | Complete 5-fold partition across **all 13,209 station groups / 5,325 Tier-1 / 207 cells**: significantly beats `APHYNITY-FP` (`-0.0158°C*`) & `DeepONet-PR` (All `-0.0156°C*`); beats `Abl_StaticDistGate` & `Abl_FixedLambda1` significantly on `outer3`; modest ID edge for `FNO-PR` (`+0.0112°C*`) & `TCN-PR` (`+0.0263°C*`) | Zero `hl_hylak_id` overlap across all 5 folds; exact `H > 500 m` tail quadrature; 0 `scan.py` warnings; 564,269 test profiles audited |
| **GlobalLakeBench-13K Spatial OOD (`loco_europe` / `loco_southhem`)** | **`2.6406°C`** Europe (#1 external) · `1.8368°C` SouthHem | Reverses `FNO-PR` (`-0.0780°C`, Turn F1 `0.475` vs `0.340`), cluster-significant wins over `DeepONet-PR*`, `LocFNO-PR*`, `APHYNITY-FP*`; confirms strong cluster-significant win over `Abl_wo_OrthoProj` on `loco_southhem` (**`-0.1613°C*`** Tier-1 / `-0.1332°C*` All) | Full-entity gate audit: $\rho(1-\lambda, d_M) = +0.566$ (Europe) / $+0.699$ (SouthHem); p05 drops to `0.899` |
| **Local Synthetic Confirmatory Blind Suite (`Bench1–3`, `test_seed=902026`)** | `1.8440` (`v3: 1.8230`) · `1.5672` · `0.4085` Fresh OOD | `350/350` unique SHA-256; Bench1 wins 5/5 ablations + simultaneous `WIN*` vs `APHYNITY-FP` (`-0.648*`) & `Abl_StaticDistGate` (`-0.177*`); Bench2 beats `Abl_StaticDistGate` (`-0.266*`) & `Abl_wo_OrthoProj` (`-0.079*`); Bench3 simultaneous `WIN*` vs `Abl_FixedLambda1` (`-0.019*`) & `Abl_StaticDistGate` (`-0.013*`) | Strict Bonferroni max-\|t\| simultaneous 95% CIs across all tasks, splits, models, and metrics |

---

## Quick Start & Full Reproducibility

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. One-Command Verification (22 Unit Tests + 5-Fold Lake Cluster CIs + Master Report + Figures & LaTeX Tables)
```bash
python reproduce_all.py --verify
```
To also recompile the double-blind ICML 2026 PDF via **XeLaTeX + BibTeX** (`paper/main.pdf`):
```bash
python reproduce_all.py --verify --paper
```

### 3. Reproducing Confirmatory Synthetic PDE Benchmarks & Theorem Diagnostics
```bash
python reproduce_all.py --retrain-local --quick   # Fast smoke check
python reproduce_all.py --retrain-local           # Full 3-seed fresh-IC confirmatory protocol
```

### 4. Reproducing Official Causal PDEBench v3.2 (`coarse64` & `native1024`)
Download official PDEBench HDF5 files from [PDEBench DaRUS](https://doi.org/10.18419/darus-2986) into `$PDEBENCH_DATA` and run:
```bash
python reproduce_all.py --pdebench "$PDEBENCH_DATA"
```

### 5. Reproducing Full 5-Fold Entity-Isolated GlobalLakeBench-13K
All per-group evaluation CSVs (`results/lake_v2/nested_v32/605525371dffba91/per_group_*.csv`) and all 5 outer + 2 LOCO entity-isolation manifests (`cache/nested_v3/{outer0..4,loco_europe,loco_southhem}/manifest.json`) are committed in this repository, so `python lake_benchmark_v2/stage5_cluster_bootstrap_v2.py --out_tag nested_v32` reproduces every 2.5° weather-cell cluster 95% CI out of the box without the raw lake database.
