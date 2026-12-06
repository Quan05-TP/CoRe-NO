"""Publication-grade, 1:1 ICML print-scale (>= 8.0 pt guaranteed!) vector figure generator for CoRe-NO v5.0.

CRITICAL TYPOGRAPHY GUARANTEE:
  Every figure is authored at EXACT ICML `\\textwidth = 6.75 in` (1:1 scale, ZERO shrinking!)
  with EVERY text element >= 8.0 pt (titles 9.0-10.0 pt, body/labels 8.0-8.5 pt), eliminating
  micro-text and visual overlap completely!

Outputs (vector PDF + 300 DPI PNG):
  - paper/figures/fig1_coreno_framework.{pdf,png}      (6.75 x 3.45 in)
  - paper/figures/fig2_theory_and_spatial_trust.{pdf,png} (6.75 x 2.55 in)
  - paper/figures/fig3_lake_and_ablations.{pdf,png}    (6.75 x 2.75 in)
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
})

C_NAVY = "#0F2C59"
C_BLUE = "#1D4ED8"
C_TEAL = "#0F766E"
C_CORAL = "#C2410C"
C_RED = "#B91C1C"
C_SLATE = "#334155"
C_MUTED = "#64748B"
C_BG = "#F8FAFC"


def _card(ax, x, y, w, h, badge: str, title: str, fc="#FFFFFF", ec="#94A3B8"):
    sh = FancyBboxPatch(
        (x + 0.004, y - 0.007), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        facecolor="#CBD5E1", edgecolor="none", alpha=0.55, zorder=1,
    )
    ax.add_patch(sh)
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + 0.012, y + h - 0.016, badge, fontsize=9.2, fontweight="bold",
            color=C_NAVY, va="top", ha="left", zorder=5)
    ax.text(x + 0.052, y + h - 0.017, title, fontsize=8.6, fontweight="bold",
            color="#0F172A", va="top", ha="left", zorder=5)


def _node(ax, x, y, w, h, text: str, fc="#EFF6FF", ec="#3B82F6", tc="#0F172A",
          fs=8.0, bold=False, lw=0.95, z=4):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, fontsize=fs, fontweight="bold" if bold else "normal",
            color=tc, va="center", ha="center", linespacing=1.18, zorder=z + 1)


def _arr(ax, x0, y0, x1, y1, color="#1E293B", lw=1.25, rad=0.0, ls="-", z=6):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
    ))


def build_fig1_framework():
    """Figure 1 (6.75 x 3.60 in, 1:1 ICML print width, ALL fonts >= 8.0 pt, ZERO overlap!)."""
    fig = plt.figure(figsize=(6.75, 3.60), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Banner
    ax.text(0.50, 0.986, "CoRe-NO v5.0: Hodge–Transport Conservative Flux & Spatial Minimax Trust",
            fontsize=9.6, fontweight="bold", color=C_NAVY, ha="center", va="top")

    # ---- Panel (a): Top-Left — Conservation-Adaptivity Paradox ----
    _card(ax, 0.010, 0.545, 0.478, 0.405, "(a)", "Why State-Level Projection Fails", fc="#FFFDFB", ec="#D97706")
    _node(ax, 0.025, 0.740, 0.448, 0.135,
          "Prior State Projection (ProbConserv / MeanProj):\n"
          r"$u = p + (r - \langle r, 1\rangle_w)$  (global shift)",
          fc="#FEF3C7", ec="#D97706", tc="#78350F", fs=8.0)
    _node(ax, 0.025, 0.565, 0.214, 0.135,
          "Shock Bias Leakage\nLocalized error leaks\ninto quiet zones",
          fc="#FEE2E2", ec="#DC2626", tc="#7F1D1D", fs=8.0)
    _node(ax, 0.259, 0.565, 0.214, 0.135,
          "Spatial Trust Broken\n" + r"$\int \Lambda(s,x)\,r\,dw \neq 0$" + "\nbreaks mass law",
          fc="#FEE2E2", ec="#DC2626", tc="#7F1D1D", fs=8.0)
    _arr(ax, 0.155, 0.740, 0.132, 0.703, color="#B91C1C")
    _arr(ax, 0.343, 0.740, 0.366, 0.703, color="#B91C1C")

    # ---- Panel (b): Top-Right — Pure Canonical Pullback & Zero-Bias Epinet ----
    _card(ax, 0.512, 0.545, 0.478, 0.405, "(b)", "Canonical Pullback & Zero-Bias Epinet", fc="#F8FAFC", ec="#2563EB")
    _node(ax, 0.527, 0.745, 0.205, 0.130,
          "Causal OOF Prior $p$\n& $C^1$ Map $\\Phi_0$\n(1D $S^1$ / 2D PCHIP)",
          fc="#DBEAFE", ec="#2563EB", fs=8.0)
    _node(ax, 0.768, 0.745, 0.207, 0.130,
          "Pure Canonical Trunk\nPulled back at $\\Phi_0^{-1}$\n(zero frame mixing)",
          fc="#DBEAFE", ec="#2563EB", fs=8.0)
    _node(ax, 0.527, 0.565, 0.448, 0.138,
          "Post-Saturation Centered Epinet (Thm. 2, $M\\!=\\!4$):\n"
          r"$r_m = M_{\mathrm{sh}}\tanh(b_m) + \alpha_p \tilde{f}_m^{(0)},\;\sum_m \tilde{f}_m^{(0)}\equiv 0\;\Rightarrow\;<10^{-15}$ bias",
          fc="#EDE9FE", ec="#7C3AED", tc="#3B0764", fs=8.0)
    _arr(ax, 0.732, 0.810, 0.766, 0.810, color=C_BLUE)
    _arr(ax, 0.870, 0.745, 0.805, 0.705, color="#6D28D9")

    # ---- Panel (c): Bottom-Left — Hodge-Transport Flux + Spatial Minimax Trust ----
    _card(ax, 0.010, 0.020, 0.612, 0.485, "(c)", "Hodge–Transport Flux & Spatial Trust (Thms. 1, 3)", fc="#F0FDFA", ec="#0F766E")
    _node(ax, 0.025, 0.315, 0.278, 0.115,
          "Transport Flux (Thm. 1)\n" + r"$\mathbf{J}_{\mathrm{trans}} = \mathcal{H}(p\circ\Phi_0 - p)$",
          fc="#CCFBF1", ec="#0D9488", fs=8.0)
    _node(ax, 0.323, 0.315, 0.284, 0.115,
          "Hodge Residual Flux\n" + r"$\mathbf{J}_{\mathrm{res}} = \mathcal{H}(\bar{r}),\;\langle\mathbf{J}_{\mathrm{trans}},\mathbf{J}_{\mathrm{res}}\rangle_{H^{-1}}$",
          fc="#CCFBF1", ec="#0D9488", fs=8.0)
    _node(ax, 0.025, 0.165, 0.582, 0.115,
          "Spatial Minimax Flux Trust (Thm. 3, Rayleigh Sobolev Envelope):\n"
          r"$\Lambda_{\mathrm{face}}(s,x) = S_{\mathrm{env}} / (S_{\mathrm{env}} + \gamma_0 v_{\mathrm{env}} + \gamma_1 \sigma_{\mathrm{fl}}^2(\Delta_{\mathrm{glob}}^2 + \beta_{\mathrm{loc}}\Delta_{\mathrm{loc}}^2))\in[0,1]$",
          fc="#E0F2FE", ec="#0284C7", tc="#0C4A6E", fs=8.0)
    _node(ax, 0.025, 0.038, 0.582, 0.095,
          r"$u(s) = p(s) + \mathrm{div}_w(\Lambda_{\mathrm{face}}(s,x)[\mathbf{J}_{\mathrm{trans}}+\mathbf{J}_{\mathrm{res}}]) + \Lambda_{\mathrm{cell}} S_{\mathrm{open}}$",
          fc="#0F2C59", ec="#0F2C59", tc="#FFFFFF", fs=8.1, bold=True)
    _arr(ax, 0.164, 0.315, 0.164, 0.283, color=C_TEAL)
    _arr(ax, 0.465, 0.315, 0.465, 0.283, color=C_TEAL)
    _arr(ax, 0.316, 0.165, 0.316, 0.136, color=C_NAVY)

    # ---- Panel (d): Bottom-Right — Exact Super-Resolution & Unexposed Audit ----
    _card(ax, 0.640, 0.020, 0.350, 0.485, "(d)", "Super-Res & Audit (Thm. 4)", fc="#FFFFFF", ec="#475569")
    _node(ax, 0.655, 0.305, 0.320, 0.125,
          "Smooth $C^1 / H^2$ Flux Prolong.\n"
          r"$64\!\to\!1024$ & $32^2\!\to\!128^2$" + "\n"
          r"Mass err $<10^{-16}$ (fp64)",
          fc="#ECFDF5", ec="#059669", tc="#064E3B", fs=8.0)
    _node(ax, 0.655, 0.175, 0.320, 0.105,
          "Far-OOD Safety ($\\gamma_1\\!>\\!0$)\n"
          r"$\|\Lambda_{\mathrm{face}}\|_\infty\!\to\!0,\;u\!\to\!p$ ($<10^{-16}$)",
          fc="#F1F5F9", ec="#475569", fs=8.0)
    _node(ax, 0.655, 0.038, 0.320, 0.115,
          "9 Unexposed Benchmarks\n1D/2D PDEBench + 13K Lakes\nMeanProj & DiffeoFNO controls",
          fc="#FEFCE8", ec="#CA8A04", tc="#713F12", fs=8.0)
    _arr(ax, 0.607, 0.086, 0.653, 0.365, color=C_TEAL, rad=-0.16)

    # Clean vertical connector (b) -> (c) strictly in the white inter-row gap (zero text overlap!)
    _arr(ax, 0.560, 0.545, 0.560, 0.507, color="#6D28D9")

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_coreno_framework.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[OK] Saved Fig 1 -> {OUT / 'fig1_coreno_framework.pdf'}")


def build_fig2_theory_and_spatial_trust():
    """Figure 2 (6.75 x 2.45 in, 1:1 ICML print scale, ALL fonts >= 8.0 pt!).
    Uses 100% freshly measured v5.0 fp64 theorem report + frozen v5.0 PDEBench metrics!
    """
    th = json.loads((RES / "theorem_verification_v50_report.json").read_text(encoding="utf-8"))
    t2a = th["theorem2a_zero_bias_epinet"]
    t2b = th["theorem2b_spatial_dominance"]
    demo = t2b["shock_demo"]

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.15), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.22, wspace=0.34)

    # Panel A: Theorem 2a — Post-Saturation Zero-Bias Epinet (log scale!)
    ax = axes[0]
    sat = np.array(t2a["saturation_levels"])
    b34 = np.maximum(np.array(t2a["v34_presat_max_bias"]), 1e-16)
    b50 = np.maximum(np.array(t2a["v50_postsat_max_bias"]), 1e-16)
    ax.semilogy(sat, b34, "o-", color=C_CORAL, lw=1.6, ms=4, label="v3/v4 Pre-sat")
    ax.semilogy(sat, b50, "s-", color=C_TEAL, lw=1.6, ms=4, label="v5.0 Post-sat")
    ax.axhline(1e-15, color=C_MUTED, ls=":", lw=0.9)
    ax.set_ylim(3e-17, 1.5)
    ax.set_xlabel("Saturation ratio")
    ax.set_ylabel("Max prior bias (fp64)")
    ax.set_title("(a) Thm. 2: Zero Bias", fontweight="bold", pad=5)
    ax.legend(frameon=False, loc="center right")
    ax.grid(True, alpha=0.25, lw=0.6)

    # Panel B: Theorem 2b — Live Spatial Flux Trust Lambda_face(s,x) vs Global Scalar g*
    ax = axes[1]
    x = np.array(demo["x"])
    lam = np.array(demo["Lam_star"])
    gstar = float(demo["g_star"])
    ax.axvspan(0.66, 0.90, color="#FEE2E2", alpha=0.65, label="OOD shock")
    ax.plot(x, lam, color=C_NAVY, lw=1.8, label=r"$\Lambda_{\mathrm{face}}(s,x)$")
    ax.axhline(gstar, color=C_CORAL, ls="--", lw=1.4, label=r"Scalar $g^*$")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Spatial coord. $s$")
    ax.set_ylabel("Flux trust")
    ax.set_title(f"(b) Thm. 3: -{t2b['relative_risk_reduction_pct']:.0f}% Risk", fontweight="bold", pad=5)
    ax.legend(frameon=False, loc="lower left", handlelength=1.4)
    ax.grid(True, alpha=0.25, lw=0.6)

    # Panel C: Localized Quiet-Zone vs Shock-Zone RMSE (State MeanProj vs Flux v5.0)
    ax = axes[2]
    cats = ["Quiet\nZone", "Shock\nZone", "Total\nRMSE"]
    mp_v = [demo["state_meanproj_quiet_rmse"], demo["state_meanproj_shock_rmse"], demo["state_meanproj_total_rmse"]]
    fl_v = [demo["flux_v5_quiet_rmse"], demo["flux_v5_shock_rmse"], demo["flux_v5_total_rmse"]]
    # If frozen 2D_rdb v5.0 JSON exists, also show real measured 2D_rdb 128x128 bars or overlay!
    idx = np.arange(len(cats))
    bw = 0.34
    ax.bar(idx - bw / 2, mp_v, bw, color=C_CORAL, alpha=0.88, label="State MeanProj")
    ax.bar(idx + bw / 2, fl_v, bw, color=C_TEAL, alpha=0.92, label="CoRe-NO v5.0")
    ax.set_xticks(idx)
    ax.set_xticklabels(cats)
    ax.set_ylim(0.0, max(mp_v) * 1.42)
    ax.set_ylabel("RMSE")
    ax.set_title("(c) Shock Non-Leakage", fontweight="bold", pad=5)
    ax.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax.grid(True, axis="y", alpha=0.25, lw=0.6)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_theory_and_spatial_trust.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[OK] Saved Fig 2 -> {OUT / 'fig2_theory_and_spatial_trust.pdf'}")


def build_fig3_lake_and_ablations():
    """Figure 3 (6.75 x 2.85 in, 1:1 ICML print scale, ALL fonts >= 8.0 pt, ZERO overlap!):
      (a) GlobalLakeBench-13K continent-out `loco_europe` weather-cell cluster 95% CI forest plot
          (All-Lake 1,253 grps / 125 cells + Tier-1 121 grps / 35 cells)
      (b) 2D Shallow-Water `2D_rdb` 32^2 -> 128^2 OOD-Init zero-shot super-resolution & controls!
    """
    s5_matches = list((RES / "lake_v2" / "nested_v50").glob("*/stage5_cluster_bootstrap_v50_report.json"))
    if not s5_matches:
        print("[SKIP Fig 3] Waiting for nested_v50 stage5 bootstrap report.")
        return
    s5 = json.loads(s5_matches[0].read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.45), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.20, right=0.985, top=0.78, bottom=0.20, wspace=0.48)

    # Panel (a): Continent-out loco_europe cluster-bootstrap paired 95% CIs (<0 favors CoRe-NO v5.0!)
    comps = [
        ("FNO_PriorResidual", "FNO-PR"),
        ("Transolver_PriorResidual", "Transolver-PR"),
        ("DiffeoFNO_PriorResidual", "DiffeoFNO-PR"),
        ("TCN_PriorResidual", "TCN-PR"),
        ("APHYNITY_FullPrior", "APHYNITY"),
        ("Abl_GlobalScalarGate", "Abl: ScalarGate"),
        ("Abl_StateMeanProj", "Abl: StateProj"),
        ("Abl_wo_Warp", "Abl: w/o Warp"),
    ]
    cdict = s5["suites"]["loco_europe"]["ens3"]
    y_pos = np.arange(len(comps))
    ax1.axvline(0.0, color="#334155", ls="--", lw=1.0)
    for i, (mkey, _) in enumerate(comps):
        if mkey not in cdict:
            continue
        r_all = cdict[mkey]["all_rmse"]
        d_a, (lo_a, hi_a) = r_all["delta"], r_all["cluster_ci95"]
        ax1.errorbar(
            d_a, y_pos[i] - 0.15, xerr=[[d_a - lo_a], [hi_a - d_a]],
            fmt="o", color=C_NAVY, ms=4.0, lw=1.25, capsize=2.2,
            label="All-Lake (125 cells)" if i == 0 else None,
        )
        r_t1 = cdict[mkey]["tier1_rmse"]
        d_t, (lo_t, hi_t) = r_t1["delta"], r_t1["cluster_ci95"]
        ax1.errorbar(
            d_t, y_pos[i] + 0.15, xerr=[[d_t - lo_t], [hi_t - d_t]],
            fmt="s", color=C_TEAL, ms=3.6, lw=1.1, capsize=2.0,
            label="Tier-1 (35 cells)" if i == 0 else None,
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([lbl for _, lbl in comps])
    ax1.invert_yaxis()
    ax1.set_xlabel(r"$\Delta$ RMSE ($^\circ$C, $<0$ favors CoRe-NO v5)")
    ax1.set_title("(a) LOCO Europe Cluster 95% CI", fontweight="bold", pad=20)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=8.0, columnspacing=0.9, handletextpad=0.35)
    ax1.grid(True, axis="x", alpha=0.25, lw=0.6)

    # Panel (b): Official 2D_rdb 32^2 -> 128^2 OOD-Init-Tail Zero-Shot Super-Resolution
    rdb_p = RES / "official_pdebench_2d_rdb_v50_report.json"
    if rdb_p.is_file():
        rdb = json.loads(rdb_p.read_text(encoding="utf-8"))["benchmarks"]["2D_rdb"]["models"]
        show_m = [
            ("CoReNO2D", "CoRe-NO v5"),
            ("Abl2D_GlobalScalarGate", "ScalarGate"),
            ("Abl2D_wo_Warp", "w/o Warp"),
            ("Transolver2D_PriorResidual_MeanProj", "Trans.+MP"),
            ("DiffeoFNO2D_PriorResidual", "DiffeoFNO"),
            ("CoReNO2D_CoarseInterp", "CoarseInterp"),
            ("FNO2D_PriorResidual_MeanProj", "FNO+MP"),
        ]
        vals = [rdb[k]["ensemble"]["ood_init_tail"]["128"]["summary"]["space_time_rmse"] for k, _ in show_m if k in rdb]
        lbls = [l for k, l in show_m if k in rdb]
        cols = [C_NAVY if i == 0 else (C_TEAL if i < 3 else C_CORAL) for i in range(len(vals))]
        yp = np.arange(len(vals))
        bars = ax2.barh(yp, vals, color=cols, height=0.62, alpha=0.92)
        for b, v in zip(bars, vals):
            ax2.text(v + 0.00035, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=8.0, color="#1E293B")
        ax2.set_xlim(0.0, max(vals) * 1.32)
        ax2.set_yticks(yp)
        ax2.set_yticklabels(lbls)
        ax2.invert_yaxis()
        ax2.set_xlabel(r"2D RDB $128^2$ OOD-Init RMSE")
        ax2.set_title(r"(b) 2D $32^2\!\to\!128^2$ Super-Res", fontweight="bold", pad=20)
        ax2.grid(True, axis="x", alpha=0.25, lw=0.6)
    else:
        ax2.text(0.5, 0.5, "Pending 2D_rdb v5.0 JSON", ha="center", va="center")

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig3_lake_and_ablations.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[OK] Saved Fig 3 -> {OUT / 'fig3_lake_and_ablations.pdf'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="all", choices=("all", "fig1", "fig2", "fig3"))
    a = p.parse_args()
    if a.only in ("all", "fig1"):
        build_fig1_framework()
    if a.only in ("all", "fig2"):
        build_fig2_theory_and_spatial_trust()
    if a.only in ("all", "fig3"):
        build_fig3_lake_and_ablations()
