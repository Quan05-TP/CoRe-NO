# CoRe-NO v3.1: Conservation-Consistent Lagrangian-Pullback Neural Operators with Epistemic Risk Shrinkage

[![ICML 2026 Double-Blind PDF](https://img.shields.io/badge/Manuscript-ICML%202026%20XeLaTeX%20PDF-1D4ED8)](paper/main.pdf)
[![Tests](https://img.shields.io/badge/Unit%20Tests-13%2F13%20PASS-15803D)](tests/)
[![Zero Leakage](https://img.shields.io/badge/Audit-Causal%20Tamper%200.0%20%7C%20Entity%20Overlap%200-0F766E)](ICML_CoReNO_v3_Master_Report.md)

Official code, verified experimental outputs, entity-isolation manifests, programmatic figure/table generators, and XeLaTeX manuscript source for **CoRe-NO v3.1** (*Conservation-Consistent Residual Neural Operator*).

<p align="center">
  <img src="paper/figures/fig1_coreno_framework.png" width="96%" alt="CoRe-NO v3.1 Methodological Framework">
</p>

## Key Algorithmic Components
1. **Lagrangian-Pullback Spectral-Continuous Operator (Theorem 1)**: Strictly monotonic $C^1$ rational-quadratic spline diffeomorphism ($\Delta\phi \ge 0.15/n$ stored in fp32/fp64 under `bf16` training) with analytic inverse, 3-layer `DepthFNOBlock` ($K = \min(12, \lfloor N_z/2\rfloor)$) + per-channel 2nd-order local differences, $M=4$ independently channel-masked residual probes, continuous warped Fourier & front-prototype readout supporting arbitrary query grids ($64 \to 1024$ zero-shot output-grid evaluation), and a minimal-action regularizer ($\lambda_{\text{act}} = 0.015$).
2. **Decision-Theoretic Minimax Scalar Shrinkage Gate (Theorem 2)**: Combines 4-probe epistemic variance $v_{\text{epist}}(x)$ and training-fold regularized Mahalanobis excess $[d_M(x)-\sqrt{\tau}]_+^2$ under validation-only $3\times 3$ calibration of $(\gamma_0,\gamma_1)$, with asymptotic far-OOD fallback $\lambda_{\text{JS}} = O(d_M^{-2})$ to the physical prior.
3. **Gauge-Consistent Orthogonal Conservation-Flux Decomposition (Theorem 3)**: Exact weighted zero-moment projection $\langle P_0 h, 1\rangle_w \equiv 0$ (`1.11e-16` closed / `1.39e-16` open in fp64), unifying zero-drift closed PDEs ($F \equiv 0$) and bounded open-flux systems ($F = M\tanh((b+\delta)/M)$), learnable collapse amplitude floor $a_{\text{floor}}$, task-gated inversion channel, and exact analytical meter-depth quadrature (`4.16e-17` error) for log-depth lake profiles.

Full proofs, exact assumptions, counterexamples, and falsifiable boundaries are in [`THEORY_AND_DESIGN.md`](THEORY_AND_DESIGN.md), [`ICML_CoReNO_v3_Master_Report.md`](ICML_CoReNO_v3_Master_Report.md), and the compiled double-blind ICML 2026 manuscript [`paper/main.pdf`](paper/main.pdf).

---

## Headline Verified Results (v3.1)

| Benchmark Suite | CoRe-NO v3.1 (`ens3`) | Key Equal-Prior / External Comparison | Statistical / Audit Status |
| :--- | :---: | :--- | :--- |
| **Official PDEBench `1D_Burgers_OOD_Nu`** (64-node / 1024-node) | **`0.0527 / 0.1258`** (`1024: 0.0467 / 0.1168`) | Beats all 16 external & full-prior baselines (`LocFNO-PR 0.1361`, `FNO-PR 0.1369`, `APHYNITY-FP 0.1406`, `DeepONet-PR 0.1773`); `moment_mae = 0.0000` | **32/32 significant 64-node `WIN*`**; 32/32 1024-node point wins; SHA-256 = 0; tamper = 0.0 |
| **Official PDEBench `1D_DiffSorp`** (64-node / 1024-node) | `ID 0.0053` / `OOD-Init 0.0061` (`1024: 0.0047`) / `OOD-Joint 0.0082` | **-29.3% vs v2** (`0.0116`); #1 among 16 external baselines on ID & OOD-Init (64 & 1024); **2.1×–5.95×** better than all 15 non-DeepONet baselines; `-16.3%` vs `Abl_StaticDistGate` (`0.0098`) | SHA-256 = 0; tamper = 0.0; `DeepONet-PR` edges OOD-Joint by `0.0001` (`0.0081`) |
| **GlobalLakeBench-13K `loco_europe`** (Continent-Out OOD) | **`2.6088°C`** Tier-1 RMSE | **19/19 point wins** (11 cluster `WIN*`): beats primary `FNO-PR` (`-0.0740°C*`), `LocFNO-PR` (`-0.1679°C*`), `DeepONet-PR` (`-0.1444°C*`), `Abl_StaticDistGate` (`-0.1066°C*`), `CoReNO v2` (`-0.2568°C*`) | Entity-isolated (`hl_hylak_id` overlap = 0); 2.5° weather-cell cluster 95% CIs |
| **GlobalLakeBench-13K `loco_southhem`** (Hemisphere-Out OOD) | **`1.8310°C`** Tier-1 RMSE | **11/11 external & full-prior point wins** (`-0.1982°C` vs v2; `-0.6730°C*` vs `XGBHuber`); cluster-significant win over `Abl_wo_OrthoProj` (`-0.1192°C*`) | Entity-isolated (`hl_hylak_id` overlap = 0); 2.5° weather-cell cluster 95% CIs |
| **GlobalLakeBench-13K `outer4`** (Entity-Isolated ID) | `2.1229°C` Tier-1 RMSE | Eliminates v2 blind-`OrthoProj` Tier-1 loss (`+0.0173 tie`); beats `XGBHuber` (`-0.0576°C*`); slightly trails `TCN-PR` / `FNO-PR` / `APHYNITY-FP` on ID before reversing on OOD | Includes both Tier-3A (`0.4899`) & All-Lake (`0.4681`) strict turnover F1 |
| **Local Synthetic `Bench1–Bench3`** (RTX 4060) | `1.7974` / `1.7235` / `0.3984` OOD | `Bench1`: **6/6 ablation wins** & simultaneous 95% CI win over `LocFNO-PR` (`-0.1435*`); `Bench2`: `-0.3060*` vs v2 & `-0.0611*` vs `wo_OrthoProj` | Simultaneous 95% CIs (`sim-27` / `sim-69`); honest caveat: `Bench1` Collapse F1 = `0.108` |

---

## Quick Start & Full Reproducibility

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. One-Command Verification (Unit Tests + Lake Cluster CIs + All Paper Figures & Tables)
Runs all 13 automated invariant/leakage unit tests, recomputes the 10,000-resample 2.5° weather-cell cluster bootstrap across all 3 entity-isolated Lake suites from committed per-group CSVs, regenerates all vector figures (`paper/figures/*.pdf`), and regenerates all LaTeX tables (`paper/tables/*.tex`) directly from the verified JSONs:
```bash
python reproduce_all.py --verify
```
To also recompile the double-blind ICML 2026 PDF via **XeLaTeX + BibTeX** (`paper/main.pdf`):
```bash
python reproduce_all.py --verify --paper
```

### 3. Reproducing Deterministic Synthetic PDE Benchmarks & Theorem Diagnostics
The three synthetic PDE datasets (`Bench1_ForcedConvDiff`, `Bench2_TwoPhaseStefan`, `Bench3_ForcedBurgers`) are deterministically generated bit-for-bit from fixed seeds (`max_diff = 0.0`, verified by `cache/v3/rebuild_prior_audit.py` and `results/local_3benchmarks_v3_data_audit.json`):
```bash
# Quick smoke check (128 steps/seed)
python reproduce_all.py --retrain-local --quick

# Full 3-seed protocol (1,000 steps/seed, seeds 13/29/47)
python verify_theorems_empirically.py
python run_local_icml_benchmarks.py
python summarize_local_v31.py
```

### 4. Reproducing Official Causal PDEBench (`1D_DiffSorp` & `1D_Burgers_OOD_Nu`, 64 & 1024 Nodes)
Download the official PDEBench HDF5 datasets from the official [PDEBench DaRUS repository](https://doi.org/10.18419/darus-2986):
- `1D_diff-sorp_NA_NA.h5`
- `1D_Burgers_Sols_Nu0.1.hdf5`, `1D_Burgers_Sols_Nu0.01.hdf5`, `1D_Burgers_Sols_Nu0.001.hdf5`

Place them into a directory `$PDEBENCH_DATA` and run:
```bash
python pdebench_official/run_pdebench_icml.py \
  --data_dir "$PDEBENCH_DATA" \
  --out_json results/official_pdebench_causal_v3_report.json \
  --tasks diffsorp,burgers --n_steps 1500 --batch_size 256
```

### 5. Reproducing Entity-Isolated GlobalLakeBench-13K
- **Stage 5 Statistical Audit (Runs immediately without raw 13K database)**: All per-group evaluation CSVs (`results/lake_v2/nested_v3/605525371dffba91/per_group_*.csv`) and entity-isolation manifests (`cache/nested_v3/{outer4,loco_europe,loco_southhem}/manifest.json`, `PurePhysics.csv`, `Classical_1D_PDE.csv`) are included in this repository, so `python lake_benchmark_v2/stage5_cluster_bootstrap_v2.py` reproduces every cluster 95% CI out of the box.
- **Full Stages 1–5 Training**: With the compiled global lake profile & forcing database mounted, run:
```bash
export TORCH_COMPILE_DISABLE=1
bash lake_benchmark_v2/run_all_rtx5090.sh --full_nested
```

---

## Repository Structure

```text
core_no_icml/
├── core_no/                        # Core CoRe-NO v3.1 architecture, losses, and minimax shrinkage gate
│   ├── models.py                   # C¹ spline diffeomorphism, 3-layer DepthFNO, 4-probe readout, gauge router, baselines
│   ├── support_gate.py             # Regularized Mahalanobis + validation-calibrated minimax shrinkage gate
│   └── losses.py                   # Minimal-action penalty, masked probe supervision, physics-consistent losses
├── benchmarks/                     # Deterministic synthetic forced PDE generators (Bench1, Bench2, Bench3)
├── pdebench_official/              # Zero-leakage causal PDEBench runner (64-node & native 1024-node evaluation)
├── lake_benchmark_v2/              # Entity-isolated nested OOF Stage 1–5 GlobalLakeBench-13K pipeline
├── tests/                          # Automated unit tests (5 core invariant + 8 lake entity-isolation/quadrature tests)
├── paper/                          # ICML 2026 Double-Blind XeLaTeX manuscript
│   ├── main.tex / main.pdf         # 8-page main body + Impact Statement + References + Appendices A–E
│   ├── references.bib              # Verified BibTeX bibliography (icml2026.bst)
│   ├── icml2026.sty / icml2026.bst # Official ICML 2026 LaTeX style files
│   ├── figures/                    # Zero-artifact vector PDF & 350-DPI PNG figures (Figs. 1–3)
│   ├── tables/                     # Programmatically generated LaTeX booktabs tables (Main + Appendix)
│   └── scripts/                    # generate_figures.py & generate_latex_tables.py (direct JSON -> paper)
├── results/                        # Complete verified v3/v3.1 JSON reports, audit manifests, per-group CSVs & logs
├── cache/nested_v3/                # Entity-isolated Lake manifests & PurePhysics/Classical_1D_PDE CSVs
├── reproduce_all.py                # One-command verification & paper build script
├── THEORY_AND_DESIGN.md            # Detailed proofs, assumptions & falsifiable boundaries
└── ICML_CoReNO_v3_Master_Report.md # Programmatically compiled full empirical report
```
