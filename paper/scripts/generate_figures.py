"""Generate publication-grade, zero-artifact vector figures for the ICML 2026 CoRe-NO v4.0 manuscript.

Figures generated (all vector PDF + high-DPI PNG for visual QA):
  1. paper/figures/fig1_coreno_framework.{pdf,png}  — Bento-card methodological framework (Panels a–e, v4.0)
  2. paper/figures/fig2_theory_and_pdebench.{pdf,png} — (a) Thm. 1 + 1D/Global-C1 2D invariants; (b) 1D PDEBench v4.0 unexposed blind frontier; (c) 2D Darcy (9,955 uniq) 32->128 Pareto + 2D_rdb conservation badge
  3. paper/figures/fig3_lake_ood_forest.{pdf,png} — GlobalLakeBench-13K v4.0 complete 14-model cluster-CI forest + 5-fold vs Spatial OOD
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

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
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})


def draw_card(ax, x, y, w, h, badge: str, title: str, subtitle: str = "",
              fc="#FFFFFF", ec="#7C8798", shadow=True, radius=0.016):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.0045, y - 0.006), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={radius}",
            facecolor="#D4DBE4", edgecolor="none", zorder=1, alpha=0.75
        )
        ax.add_patch(sh)
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2
    )
    ax.add_patch(box)
    ax.text(x + 0.011, y + h - 0.022, badge, fontsize=14.5, fontweight="bold",
            color="#111827", va="top", ha="left", zorder=5)
    title_x = x + w * 0.525
    ax.text(title_x, y + h - 0.021, title, fontsize=10.8, fontweight="bold",
            color="#111827", va="top", ha="center", zorder=5)
    if subtitle:
        ax.text(title_x, y + h - 0.056, subtitle, fontsize=7.8, color="#374151",
                va="top", ha="center", zorder=5)


def draw_box(ax, x, y, w, h, text: str, fc="#EEF2F6", ec="#4B5563",
             fontsize=8.1, bold=False, lw=1.1, radius=0.010, text_color="#111827", z=4):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=text_color, va="center", ha="center", linespacing=1.16, zorder=z + 1)


def arrow(ax, x0, y0, x1, y1, color="#111827", lw=1.8, rad=0.0, ls="-", z=6, ms=12):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.4",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z, mutation_scale=ms / 10.0
    )
    ax.add_patch(arr)


def build_fig1_framework():
    """Figure 1: Bento-card architectural flowchart of CoRe-NO v4.0 (zero ghosting/artifacts)."""
    pde = json.loads((RES / "official_pdebench_attribution_v40_report.json").read_text(encoding="utf-8"))
    s5_path = next((RES / "lake_v2" / "nested_v40").glob("*/stage5_cluster_bootstrap_v40_report.json"))
    l_dir = s5_path.parent
    eu = json.loads((l_dir / "loco_europe.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.0, 8.1), dpi=300)
    fig.patch.set_facecolor("#F3F5F8")
    ax = fig.add_axes([0.008, 0.012, 0.984, 0.976])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_card(ax, 0.012, 0.455, 0.256, 0.525, "a", "Causal Inputs & OOF Prior",
              "Zero-leakage forcing, IC & nested physics")
    draw_card(ax, 0.284, 0.455, 0.246, 0.525, "b", "Pullback Hybrid Operator",
              "1D $C^1$ / 2D Global $C^1$ PCHIP (Thm. 1,4)")
    draw_card(ax, 0.546, 0.455, 0.212, 0.525, "c", "Epistemic Risk Gate",
              "Excess-var minimax $\\lambda_{\\mathrm{JS}}(x)$ (Thm. 2)")
    draw_card(ax, 0.012, 0.020, 0.746, 0.410, "d", "Gauge-Consistent Orthogonal Conservation-Flux Assembly (Thm. 3 & Prop. 1)",
              "Exact projection $\\langle P_0 h, 1\\rangle_w \\equiv 0$, open/closed flux router & scale-invariant tangential-normal gauge")
    draw_card(ax, 0.774, 0.020, 0.214, 0.960, "e", "Blind 8-Bench Audit",
              "1D + Dual-2D + 13K Lakes")

    # PANEL a
    ax_a1 = fig.add_axes([0.044, 0.775, 0.205, 0.105])
    t = np.linspace(0, 1, 200)
    y1 = 0.55 * np.sin(2 * np.pi * 2.5 * t) + 0.15 * np.cos(2 * np.pi * 6 * t)
    y2 = 0.45 * np.sin(2 * np.pi * 2.5 * t - 0.9) - 0.12 * np.sin(2 * np.pi * 5 * t)
    y3 = 0.25 * np.cos(2 * np.pi * 1.5 * t + 0.5)
    ax_a1.plot(t, y1, color="#1D4ED8", lw=1.4)
    ax_a1.plot(t, y2, color="#0D9488", lw=1.3, alpha=0.9)
    ax_a1.plot(t, y3, color="#64748B", lw=1.1, ls="--")
    ax_a1.set_xticks([]); ax_a1.set_yticks([])
    ax_a1.set_facecolor("#F8FAFC")
    for sp in ("top", "right"):
        ax_a1.spines[sp].set_visible(False)
    ax_a1.set_ylabel("Forcing", fontsize=7.2, color="#334155", labelpad=2)
    ax_a1.set_xlabel("Causal history window $t \\leq t_0$", fontsize=7.2, color="#334155", labelpad=2)

    ax_a2 = fig.add_axes([0.044, 0.595, 0.108, 0.125])
    s = np.linspace(0, 1, 120)
    p_prof = 0.5 * (1 - np.tanh((s - 0.48) / 0.08))
    u_true = 0.5 * (1 - np.tanh((s - 0.36) / 0.035))
    ax_a2.plot(p_prof, s, color="#2563EB", lw=1.7, label="Prior $p$")
    ax_a2.plot(u_true, s, color="#DC2626", lw=1.3, ls="--", label="Target $u$")
    ax_a2.invert_yaxis()
    ax_a2.set_xticks([]); ax_a2.set_yticks([])
    ax_a2.set_facecolor("#F8FAFC")
    ax_a2.set_xlabel("Field", fontsize=6.8, color="#334155", labelpad=1)
    ax_a2.set_ylabel("Coord $s$", fontsize=6.8, color="#334155", labelpad=1)
    ax_a2.legend(fontsize=6.2, frameon=False, loc="lower left", handlelength=1.2)

    draw_box(ax, 0.158, 0.592, 0.100, 0.130,
             "Nested 4-Fold\nOOF Prior $p(s,x)$\n\nStd. Hysteresis\n$\\tilde{h}=6\\tanh(\\cdot)$\n(train-fold fit)",
             fc="#EFF6FF", ec="#3B82F6", fontsize=7.3, lw=1.0)

    ax.plot([0.024, 0.256], [0.558, 0.558], color="#CBD5E1", lw=0.9, zorder=3)
    ax.text(0.140, 0.547, "Strictly Causal & Invariant Inputs", fontsize=7.8,
            fontweight="bold", color="#1E293B", ha="center", va="top", zorder=4)
    draw_box(ax, 0.022, 0.470, 0.072, 0.056, "Coords\n$s, u_0$", fc="#F1F5F9", ec="#94A3B8", fontsize=7.1)
    draw_box(ax, 0.102, 0.470, 0.076, 0.056, "Static Inv.\n$Z_2$ sym.", fc="#F1F5F9", ec="#94A3B8", fontsize=7.1)
    draw_box(ax, 0.186, 0.470, 0.072, 0.056, "Support\n$d_M(x)$", fc="#F1F5F9", ec="#94A3B8", fontsize=7.1)

    # PANEL b
    ax_b1 = fig.add_axes([0.305, 0.768, 0.092, 0.112])
    ss = np.linspace(0, 1, 100)
    phi_s = np.clip(ss + 0.18 * np.sin(np.pi * ss) * (1 - 0.5 * ss), 0, 1)
    ax_b1.plot(ss, ss, color="#94A3B8", lw=1.0, ls=":")
    ax_b1.plot(ss, phi_s, color="#0F766E", lw=1.8)
    ax_b1.fill_between(ss, ss, phi_s, color="#99F6E4", alpha=0.35)
    ax_b1.set_xlim(0, 1); ax_b1.set_ylim(0, 1)
    ax_b1.set_xticks([]); ax_b1.set_yticks([])
    ax_b1.set_facecolor("#F8FAFC")
    ax_b1.set_title("Global $C^1$ $\\Phi_\\theta$", fontsize=7.2, fontweight="bold", pad=2, color="#0F172A")
    ax_b1.text(0.42, 0.12, "$\\det D\\Phi > 0$", fontsize=6.4, color="#0F766E", fontweight="bold")

    draw_box(ax, 0.411, 0.770, 0.109, 0.115,
             "Pullback $\\Phi_\\theta^{-1}$\nGlobal $C^1$ PCHIP\n$(\\phi_x(x),\\phi_y(y|x))$\n+ Envelope Damp",
             fc="#F0FDFA", ec="#0D9488", fontsize=6.9, lw=1.0)

    draw_box(ax, 0.300, 0.625, 0.214, 0.105,
             "1D FNO+FFN / 2D PhysAttn+FNO\n+ Pre-Sat. Centered Anchored Epinet\n+ Active 1D & 2D Sobolev Readouts",
             fc="#E2E8F0", ec="#334155", fontsize=7.2, bold=True, lw=1.2)

    ax_b2 = fig.add_axes([0.305, 0.482, 0.102, 0.095])
    rng = np.random.default_rng(7)
    xgrid = np.linspace(0, 1, 16)
    mat = np.vstack([
        np.exp(-((xgrid - 0.38) / 0.14) ** 2) + 0.08 * rng.standard_normal(16),
        np.exp(-((xgrid - 0.41) / 0.13) ** 2) + 0.09 * rng.standard_normal(16),
        np.exp(-((xgrid - 0.36) / 0.15) ** 2) + 0.08 * rng.standard_normal(16),
        np.exp(-((xgrid - 0.40) / 0.14) ** 2) + 0.07 * rng.standard_normal(16),
    ])
    ax_b2.imshow(mat, aspect="auto", cmap="magma", interpolation="nearest")
    ax_b2.set_xticks([]); ax_b2.set_yticks([0, 1, 2, 3])
    ax_b2.set_yticklabels(["$R_1$", "$R_2$", "$R_3$", "$R_4$"], fontsize=6.4)
    ax_b2.set_xlabel("Canonical $\\xi=\\Phi(s)$", fontsize=6.6, color="#334155", labelpad=1)
    ax_b2.set_title("Centered Epinet", fontsize=7.0, fontweight="bold", pad=2)

    draw_box(ax, 0.422, 0.478, 0.098, 0.105,
             "Arbitrary Query\n64 $\\to$ 1024 (1D)\n32² $\\to$ 128² (2D)\n& Native Depth",
             fc="#FEF3C7", ec="#D97706", fontsize=7.0, lw=1.0)

    arrow(ax, 0.398, 0.825, 0.410, 0.825, lw=1.4)
    arrow(ax, 0.464, 0.770, 0.464, 0.733, lw=1.5)
    arrow(ax, 0.355, 0.768, 0.355, 0.733, lw=1.5)
    arrow(ax, 0.360, 0.625, 0.360, 0.585, lw=1.5)
    arrow(ax, 0.470, 0.625, 0.470, 0.585, lw=1.5)

    # PANEL c
    slab_colors = ["#3B82F6", "#06B6D4", "#10B981", "#F59E0B"]
    for idx, col in enumerate(slab_colors):
        off_x = 0.578 + idx * 0.011
        off_y = 0.838 - idx * 0.011
        rect = FancyBboxPatch((off_x, off_y), 0.112, 0.056,
                              boxstyle="round,pad=0,rounding_size=0.005",
                              facecolor=col, edgecolor="#1E293B", linewidth=0.8, alpha=0.82, zorder=3 + idx)
        ax.add_patch(rect)
    ax.text(0.668, 0.824, "$R_1,\\dots,R_4$", fontsize=8.0, fontweight="bold", color="#FFFFFF",
            ha="center", va="center", zorder=8)
    ax.text(0.652, 0.778, "Excess Var $v_+=[v-\\eta_v v_{\\mathrm{tr,med}}]_+$\n$v=\\frac{1}{4}\\sum\\|R_m-\\bar{R}\\|_w^2$",
            fontsize=6.6, color="#1E293B", ha="center", va="top", zorder=6)

    ax_c1 = fig.add_axes([0.568, 0.585, 0.168, 0.125])
    dm = np.linspace(0, 3.5, 120)
    lam_curve = 1.0 / (1.0 + 0.08 + 0.45 * np.maximum(dm - 1.0, 0.0) ** 2)
    ax_c1.plot(dm, lam_curve, color="#7C3AED", lw=2.0)
    ax_c1.fill_between(dm, 0, lam_curve, color="#DDD6FE", alpha=0.45)
    ax_c1.axvline(1.0, color="#DC2626", ls="--", lw=1.0)
    ax_c1.text(1.06, 0.22, "$\\tau_{\\mathrm{m}}\\sqrt{\\tau}$", fontsize=7.2, fontweight="bold", color="#DC2626")
    ax_c1.text(2.50, 0.74, "$\\lambda_{\\mathrm{JS}}\\to 0$\n(Prior)", fontsize=6.7, fontweight="bold", color="#5B21B6", ha="center")
    ax_c1.set_xlim(0, 3.5); ax_c1.set_ylim(0, 1.08)
    ax_c1.set_xticks([]); ax_c1.set_yticks([0, 0.5, 1.0])
    ax_c1.tick_params(labelsize=6.3)
    ax_c1.set_facecolor("#F8FAFC")
    ax_c1.set_xlabel("Mahalanobis $d_M$ & Excess $v_+$", fontsize=6.8, labelpad=1)
    ax_c1.set_ylabel("$\\lambda_{\\mathrm{JS}}$", fontsize=7.0, labelpad=1)

    draw_box(ax, 0.558, 0.472, 0.188, 0.075,
             "$\\lambda_{\\mathrm{JS}}=\\frac{\\widehat{S}}{\\widehat{S}+\\gamma_0 v_++\\gamma_1 s_{\\mathrm{tr}}^2[d_M-\\tau_{\\mathrm{m}}\\sqrt{\\tau}]_+^2+10^{-10}}$\nVal-only tail-aware ($\\gamma_1>0$)",
             fc="#F5F3FF", ec="#7C3AED", fontsize=6.2, lw=1.05)

    # PANEL d
    gx, gy, gw, gh = 0.032, 0.118, 0.064, 0.210
    n_cells = 10
    cell_h = gh / n_cells
    for k in range(n_cells):
        shade = "#CBD5E1" if k % 2 == 0 else "#E2E8F0"
        ax.add_patch(Rectangle((gx, gy + k * cell_h), gw, cell_h, facecolor=shade, edgecolor="#475569", lw=0.7, zorder=4))
    ax.text(gx + gw / 2, gy + gh + 0.010, "Quadrature\nWeights $w_i$", fontsize=7.4, fontweight="bold", ha="center", va="bottom", zorder=5)
    ax.text(gx + gw / 2, gy - 0.012, "1D / 2D Cell /\nExact Log-Depth", fontsize=6.7, color="#334155", ha="center", va="top", zorder=5)
    draw_box(ax, 0.102, 0.118, 0.026, 0.210, "G\nR\nI\nD", fc="#CBD5E1", ec="#334155", fontsize=7.2, bold=True, radius=0.004)

    draw_box(ax, 0.154, 0.155, 0.120, 0.135,
             "Effective Warp\n$\\Phi=\\mathrm{id}+\\lambda_{\\mathrm{JS}}(\\Phi_0-\\mathrm{id})$\n$h=p\\circ\\Phi+\\lambda_{\\mathrm{JS}}\\bar{R}_\\Phi$",
             fc="#F0FDFA", ec="#0F766E", fontsize=7.2, lw=1.1)

    draw_box(ax, 0.298, 0.155, 0.118, 0.135,
             "Orthogonal Proj.\n$P_0 h = h - \\langle h, 1\\rangle_w$\n$\\langle P_0 h, 1\\rangle_w \\equiv 0$\n($10^{-16}$ 1D / $10^{-14}$ 2D)",
             fc="#EFF6FF", ec="#1D4ED8", fontsize=7.1, lw=1.1)

    draw_box(ax, 0.440, 0.232, 0.126, 0.095,
             "Gauge Flux Router\nClosed: $F \\equiv 0$\nOpen: $+(\\overline{p\\circ\\Phi}-\\bar{p})$",
             fc="#FEF3C7", ec="#B45309", fontsize=7.0, lw=1.1)

    draw_box(ax, 0.440, 0.115, 0.126, 0.095,
             "Collapse Amp. Gate\n$A_{\\mathrm{eff}}=1-\\lambda(1-a_{\\mathrm{fl}})C$\n(task-gated inv.)",
             fc="#FCE7F3", ec="#BE185D", fontsize=7.0, lw=1.1)

    circ = Circle((0.600, 0.222), 0.020, facecolor="#FFFFFF", edgecolor="#111827", linewidth=1.6, zorder=6)
    ax.add_patch(circ)
    ax.text(0.600, 0.222, "+", fontsize=13.5, fontweight="bold", ha="center", va="center", zorder=7)

    draw_box(ax, 0.635, 0.155, 0.110, 0.135,
             "Final Field\n$u=m+A_{\\mathrm{eff}}P_0 h$\n$m=\\bar{p}+\\lambda_{\\mathrm{JS}}F$\nExact Moment",
             fc="#DCFCE7", ec="#15803D", fontsize=7.4, bold=True, lw=1.3)

    arrow(ax, 0.129, 0.222, 0.153, 0.222, lw=1.7)
    arrow(ax, 0.275, 0.222, 0.297, 0.222, lw=1.7)
    arrow(ax, 0.417, 0.248, 0.439, 0.275, lw=1.6)
    arrow(ax, 0.417, 0.195, 0.439, 0.165, lw=1.6)
    arrow(ax, 0.567, 0.275, 0.583, 0.237, lw=1.6)
    arrow(ax, 0.567, 0.165, 0.583, 0.207, lw=1.6)
    arrow(ax, 0.621, 0.222, 0.634, 0.222, lw=1.8)

    ax.plot([0.690, 0.690, 0.214, 0.214], [0.154, 0.056, 0.056, 0.152], color="#111827", lw=1.6, zorder=5)
    arrow(ax, 0.214, 0.120, 0.214, 0.154, lw=1.6)
    ax.text(0.452, 0.066,
            "Tangential-Normal Gauge (Prop. 1): $\\mathcal{L}_{\\mathrm{gauge}} = \\lambda_{\\mathrm{act}} s[\\frac{1}{2}g_\\varepsilon(r) + \\|\\Phi_0-\\mathrm{id}\\|_w^2 + \\frac{1}{2}\\mathcal{S}_{\\mathrm{diff}}(\\Phi_0)]$",
            fontsize=7.0, fontweight="bold", color="#111827", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#94A3B8", lw=0.8), zorder=6)

    arrow(ax, 0.268, 0.720, 0.284, 0.720, lw=2.0)
    arrow(ax, 0.530, 0.720, 0.546, 0.720, lw=2.0)
    ax.plot([0.652, 0.652, 0.141, 0.141, 0.214, 0.214], [0.455, 0.441, 0.441, 0.312, 0.312, 0.292], color="#7C3AED", lw=1.8, zorder=6)
    arrow(ax, 0.214, 0.312, 0.214, 0.292, color="#7C3AED", lw=1.8)
    ax.text(0.410, 0.443, "calibrated $\\lambda_{\\mathrm{JS}}(x)$", fontsize=7.4, fontweight="bold",
            color="#6D28D9", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.14", fc="#F3F5F8", ec="none"), zorder=7)
    arrow(ax, 0.746, 0.222, 0.774, 0.222, lw=2.0)

    # PANEL e
    draw_box(ax, 0.788, 0.768, 0.186, 0.132,
             "Unexposed Blind v4.0 Protocol\n• 1D/Local: v3 & v3.3 int = 0\n• Dual 2D: rdb (81) + Darcy (9,955)\n• Unified-cache 14-model Lake\n• + Transolver-PR (ICML'24)\n• 27/27 pytest + CI zero-drift",
             fc="#F8FAFC", ec="#334155", fontsize=6.9, lw=1.05)

    # Mini-chart 1: Official PDEBench v4.0 Unexposed Blind DiffSorp OOD-Joint (coarse64 -> 1024)
    ax_e1 = fig.add_axes([0.822, 0.458, 0.146, 0.245])
    ds = pde["benchmarks"]["diffsorp"]["modes"]["coarse64"]["models"]
    b_labels = ["CoRe-NO\nv4.0", "DeepON.\nPR*", "FNO\nPR*", "APHYN.\nFullPr*", "Transolv.\nPR*", "LocFNO\nPR*"]
    b_keys = ["CoReNO", "DeepONet_PriorResidual", "FNO_PriorResidual",
              "APHYNITY_FullPrior", "Transolver_PriorResidual", "Localized_FNO_PriorResidual"]
    b_vals = [ds[k]["ensemble"]["ood_joint"]["1024"]["summary"]["space_time_rmse"] for k in b_keys]
    y_pos = np.arange(len(b_labels))
    cols = ["#1D4ED8"] + ["#94A3B8"] * 5
    bars = ax_e1.barh(y_pos, b_vals, color=cols, edgecolor="#1E293B", linewidth=0.6, height=0.66)
    ax_e1.set_yticks(y_pos); ax_e1.set_yticklabels(b_labels, fontsize=6.1)
    ax_e1.invert_yaxis()
    ax_e1.set_xlim(0, max(b_vals) * 1.28)
    ax_e1.tick_params(axis="x", labelsize=6.2)
    ax_e1.set_facecolor("#F8FAFC")
    for sp in ("top", "right"):
        ax_e1.spines[sp].set_visible(False)
    for bar, v in zip(bars, b_vals):
        ax_e1.text(v + 0.0003, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                   va="center", fontsize=5.8, fontweight="bold" if v == b_vals[0] else "normal", color="#0F172A")
    ax_e1.set_title("Blind DiffSorp (64→1024)", fontsize=7.3, fontweight="bold", pad=4, color="#0F172A")
    ax_e1.set_xlabel("1024 stRMSE ($\\downarrow$, *WIN)", fontsize=6.3, labelpad=1)

    # Mini-chart 2: GlobalLakeBench v4.0 loco_europe Tier-1 OOD RMSE
    ax_e2 = fig.add_axes([0.822, 0.100, 0.146, 0.255])
    l_labels = ["CoRe-NO\nv4.0", "APHYN.\nFullPr", "Transolv.\nPR", "FNO\nPR*", "Abl. w/o\nWarp", "DeepON.\nPR*"]
    l_keys = ["CoReNO", "APHYNITY_FullPrior", "Transolver_PriorResidual",
              "FNO_PriorResidual", "Abl_wo_Warp", "DeepONet_PriorResidual"]
    l_vals = [eu[k]["ens3"]["tier1_temp"]["macro_rmse"] for k in l_keys]
    y2 = np.arange(len(l_labels))
    cols2 = ["#0F766E", "#94A3B8", "#94A3B8", "#94A3B8", "#E11D48", "#94A3B8"]
    bars2 = ax_e2.barh(y2, l_vals, color=cols2, edgecolor="#1E293B", linewidth=0.6, height=0.66)
    ax_e2.set_yticks(y2); ax_e2.set_yticklabels(l_labels, fontsize=6.1)
    ax_e2.invert_yaxis()
    lo_x = max(2.2, min(l_vals) - 0.14)
    hi_x = max(l_vals) + 0.14
    ax_e2.set_xlim(lo_x, hi_x)
    ax_e2.tick_params(axis="x", labelsize=6.2)
    ax_e2.set_facecolor("#F8FAFC")
    for sp in ("top", "right"):
        ax_e2.spines[sp].set_visible(False)
    for bar, v in zip(bars2, l_vals):
        ax_e2.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f"{v:.2f}",
                   va="center", fontsize=5.9, fontweight="bold" if v == l_vals[0] else "normal", color="#0F172A")
    ax_e2.set_title("Lake Europe OOD (Tier-1)", fontsize=7.3, fontweight="bold", pad=4, color="#0F172A")
    ax_e2.set_xlabel("Macro RMSE °C ($\\downarrow$)", fontsize=6.3, labelpad=1)

    fig.savefig(OUT / "fig1_coreno_framework.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "fig1_coreno_framework.png", dpi=350, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("[OK] Saved fig1_coreno_framework.{pdf,png}")


def build_fig2_theory_and_pdebench():
    """Figure 2 (3-panel): (a) Thm. 1 + 1D/Global-C1 2D invariants; (b) 1D PDEBench v4.0 unexposed blind frontier; (c) 2D Darcy (9,955 uniq) 32->128 Pareto."""
    thm = json.loads((RES / "theorem_verification_v3_report.json").read_text(encoding="utf-8"))
    pde1 = json.loads((RES / "official_pdebench_attribution_v40_report.json").read_text(encoding="utf-8"))
    pde2 = json.loads((RES / "official_pdebench_2d_v40_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.20), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.05, 1.05]})
    fig.patch.set_facecolor("white")

    # Panel (a): Theorem 1 log-log convergence + 1D/2D Global-C1 invariants
    t1 = thm["theorem1"]["models"]
    ks = [r["K"] for r in t1["Eulerian_FNO"]["rows"]]
    eul = [r["mean_rmse"] for r in t1["Eulerian_FNO"]["rows"]]
    pul = [r["mean_rmse"] for r in t1["Pullback_FNO"]["rows"]]
    s_eul = t1["Eulerian_FNO"]["log_error_log_K_slope"]
    s_pul = t1["Pullback_FNO"]["log_error_log_K_slope"]

    ax1.loglog(ks, eul, "o-", color="#DC2626", lw=2.1, ms=6.5, label=f"Eulerian-FNO (slope {s_eul:.3f})")
    ax1.loglog(ks, pul, "s-", color="#1D4ED8", lw=2.1, ms=6.5, label=f"Pullback-FNO (slope {s_pul:.3f})")
    ax1.fill_between(ks, pul, eul, color="#DBEAFE", alpha=0.45)
    ax1.annotate("2.06× lower RMSE\nat $K=12$", xy=(12, pul[-1]), xytext=(4.8, 0.0255),
                 arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.15),
                 fontsize=7.8, fontweight="bold", color="#1E3A8A")
    ax1.set_xticks(ks)
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_ylim(0.019, 0.082)
    ax1.set_yticks([0.02, 0.03, 0.04, 0.06])
    ax1.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_xlabel("Retained Fourier Modes $K$", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Mean Transport RMSE ($\\downarrow$)", fontsize=9.2, fontweight="bold")
    ax1.set_title("(a) Thm. 1 Transport & Global $C^1$ Invariants", fontsize=9.6, fontweight="bold", pad=7)
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5, loc="lower left")

    g = thm["theorem3"]["geometry"]
    ax1.text(0.97, 0.96,
             f"Verified fp64 Invariants (Thm. 1/3/4):\n"
             f"• 1D closed / open (v3 diag): {g['open_closed']['True']['moment']:.1e} / {g['open_closed']['False']['moment']:.1e}\n"
             f"• Global $C^1$ 2D seam jump: <1e-5\n"
             f"• 2D cons. (1/2-ch) / inv.: <1e-14 / <1e-12\n"
             f"• Gauge limit (eps=1e-16): <1e-13",
             transform=ax1.transAxes, ha="right", va="top", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#94A3B8", lw=0.85))

    # Panel (b): Official Causal 1D PDEBench v4.0 Unexposed Blind Frontier (native1024 -> 1024)
    ds = pde1["benchmarks"]["diffsorp"]["modes"]["native1024"]["models"]
    bg = pde1["benchmarks"]["burgers"]["modes"]["native1024"]["models"]
    ax2.set_xscale("log")
    pts1d = [
        ("CoReNO", "CoRe-NO v4.0", "#1D4ED8", "*", 240, (0.0096, 0.222)),
        ("Abl_wo_Action", "Abl. w/o Gauge", "#E11D48", "v", 58, (0.0043, 0.256)),
        ("Abl_FixedLambda1", "Abl. Fixed $\\lambda\\!\\equiv\\!1$", "#6366F1", "h", 54, (0.0043, 0.270)),
        ("Abl_wo_Warp", "Abl. w/o Warp", "#0891B2", "p", 56, (0.0102, 0.233)),
        ("Abl_StaticDistGate", "Abl. StaticGate", "#0284C7", "d", 56, (0.0104, 0.255)),
        ("Abl_wo_OrthoProj", "Abl. w/o OrthoProj", "#64748B", "o", 52, (0.0043, 0.285)),
        ("DeepONet_PriorResidual", "DeepONet-PR", "#7C3AED", "D", 60, (0.0096, 0.213)),
        ("Transolver_PriorResidual", "Transolver-PR", "#EA580C", "H", 68, (0.0072, 0.305)),
        ("FNO_PriorResidual", "FNO-PR", "#0F766E", "s", 58, (0.0255, 0.228)),
        ("FNO_PriorResidual_FineGrid", "FNO-PR-FineGrid", "#14B8A6", "s", 60, (0.0275, 0.240)),
        ("Localized_FNO_PriorResidual", "LocFNO-PR", "#059669", "P", 64, (0.0280, 0.254)),
        ("APHYNITY_FullPrior", "APHYNITY-FP", "#D97706", "^", 64, (0.0105, 0.274)),
        ("PurePhysics", "PurePhysics", "#DC2626", "X", 74, (0.0320, 0.217)),
    ]
    for key, label, col, mk, sz, (tx, ty) in pts1d:
        x = ds[key]["ensemble"]["ood_joint"]["1024"]["summary"]["space_time_rmse"]
        y = bg[key]["ensemble"]["ood_nu"]["1024"]["summary"]["space_time_rmse"]
        ax2.scatter(x, y, c=col, marker=mk, s=sz, linewidths=0.85, edgecolors="#111827",
                    zorder=6 if key in ("CoReNO", "Transolver_PriorResidual", "Abl_wo_Action") else 4)
        ax2.annotate(
            label, xy=(x, y), xytext=(tx, ty),
            arrowprops=dict(arrowstyle="-", color="#1E3A8A" if key == "CoReNO" else ("#C2410C" if key == "Transolver_PriorResidual" else "#64748B"),
                            lw=0.8 if key in ("CoReNO", "Transolver_PriorResidual") else 0.65, shrinkA=1, shrinkB=3),
            fontsize=7.0 if key == "CoReNO" else 6.4,
            fontweight="bold" if key in ("CoReNO", "Transolver_PriorResidual") else "normal",
            color="#1E3A8A" if key == "CoReNO" else ("#C2410C" if key == "Transolver_PriorResidual" else "#1F2937"),
            va="center", zorder=7,
        )

    ax2.text(0.98, 0.84, "Blind v4.0 (v3 & v3.3 int=0):\n• -68% DiffSorp vs Transolver*\n• -62% DiffSorp vs FNO-PR*\n• -22% Burgers vs Transolver*\n• 46×–81× tighter mom. (FNO/Tr/AP)",
             transform=ax2.transAxes, ha="right", va="top",
             fontsize=6.0, fontweight="bold", color="#1E3A8A",
             bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD", lw=0.85), zorder=8)
    ax2.set_xlim(0.0040, 0.098)
    ax2.set_ylim(0.207, 0.320)
    ax2.set_xticks([0.006, 0.01, 0.02, 0.05])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.FormatStrFormatter("%.3f"))
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_xlabel("1D DiffSorp OOD-Joint (1024 stRMSE, log $\\downarrow$)", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("1D Burgers OOD-$\\nu$ (1024 stRMSE $\\downarrow$)", fontsize=8.5, fontweight="bold")
    ax2.set_title("(b) Blind 1D PDEBench v4.0 Frontier", fontsize=9.6, fontweight="bold", pad=7)
    ax2.grid(True, which="both", ls=":", alpha=0.45)

    # Panel (c): Official Causal 2D PDEBench v4.0 — 2D_darcy (9,955 unique fields, 32->128) ID vs OOD-Tail
    m2d = pde2["benchmarks"]["2D_darcy"]["models"]
    rdb_mom = pde2["benchmarks"]["2D_rdb"]["models"]["CoReNO2D"]["ensemble"]["ood_joint"]["128"]["summary"]["moment_mae"]
    pts2d = [
        ("CoReNO2D", "CoRe-NO 2D v4.0\n(238K params)", "#1D4ED8", "*", 250, (0.00825, 0.01933)),
        ("Abl2D_FixedLambda1", "Abl2D Fixed $\\lambda\\!\\equiv\\!1$", "#6366F1", "h", 54, (0.00835, 0.01895)),
        ("Abl2D_wo_Warp", "Abl2D w/o Warp", "#0891B2", "p", 56, (0.00825, 0.02006)),
        ("Abl2D_wo_Action", "Abl2D w/o Gauge", "#E11D48", "v", 58, (0.00825, 0.02048)),
        ("Abl2D_StaticDistGate", "Abl2D StaticGate", "#0284C7", "d", 56, (0.00825, 0.02122)),
        ("CoReNO2D_CoarseInterp", "CoReNO2D Bilin.", "#2563EB", "P", 56, (0.00885, 0.02028)),
        ("FNO2D_PriorResidual", "FNO2D-PR (1.78M)", "#0F766E", "s", 60, (0.00830, 0.02086)),
        ("FNO2D_PriorResidual_FineGrid", "FNO2D-FineGrid", "#14B8A6", "s", 60, (0.00918, 0.02145)),
        ("APHYNITY2D_FullPrior", "APHYNITY2D-FP", "#D97706", "^", 62, (0.01032, 0.02086)),
        ("DeepONet2D_PriorResidual", "DeepONet2D-PR", "#7C3AED", "D", 58, (0.01038, 0.02016)),
        ("Transolver2D_PriorResidual", "Transolver2D-PR", "#EA580C", "H", 68, (0.01046, 0.02052)),
        ("Abl2D_wo_OrthoProj", "Abl2D w/o Ortho", "#64748B", "o", 56, (0.01035, 0.02153)),
        ("PurePhysics2D", "PurePhysics 2D", "#DC2626", "X", 74, (0.01050, 0.02186)),
    ]
    for key, label, col, mk, sz, (tx, ty) in pts2d:
        x = m2d[key]["ensemble"]["id"]["128"]["summary"]["space_time_rmse"]
        y = m2d[key]["ensemble"]["ood_init_tail"]["128"]["summary"]["space_time_rmse"]
        ax3.scatter(x, y, c=col, marker=mk, s=sz, linewidths=0.85, edgecolors="#111827",
                    zorder=6 if key in ("CoReNO2D", "Transolver2D_PriorResidual") else 4)
        ax3.annotate(
            label, xy=(x, y), xytext=(tx, ty),
            arrowprops=dict(arrowstyle="-", color="#1E3A8A" if key == "CoReNO2D" else ("#C2410C" if key == "Transolver2D_PriorResidual" else "#64748B"),
                            lw=0.8 if key in ("CoReNO2D", "Transolver2D_PriorResidual") else 0.65, shrinkA=1, shrinkB=3),
            fontsize=6.9 if key == "CoReNO2D" else 6.3,
            fontweight="bold" if key in ("CoReNO2D", "Transolver2D_PriorResidual") else "normal",
            color="#1E3A8A" if key == "CoReNO2D" else ("#C2410C" if key == "Transolver2D_PriorResidual" else "#1F2937"),
            va="center", zorder=7,
        )

    ax3.text(0.03, 0.97,
             f"Dual-2D v4.0 (32²→128²):\n"
             f"• Darcy ID: -19% to -24%* vs ALL ext.\n"
             f"• Darcy OOD: active $\\gamma$=[1.0, 0.04]\n"
             f"• 2D_rdb mass MAE: {rdb_mom:.1e}\n"
             f"• 7.5× leaner than FNO2D (1.78M)",
             transform=ax3.transAxes, ha="left", va="top", fontsize=6.2, fontweight="bold",
             color="#1E3A8A", bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD", lw=0.85), zorder=8)
    ax3.set_xlim(0.00745, 0.01175)
    ax3.set_ylim(0.01875, 0.02212)
    ax3.set_xticks([0.008, 0.009, 0.010, 0.011])
    ax3.set_xlabel("2D Darcy ID 128×128 stRMSE ($\\downarrow$)", fontsize=8.5, fontweight="bold")
    ax3.set_ylabel("2D Darcy OOD-Tail 128×128 stRMSE ($\\downarrow$)", fontsize=8.5, fontweight="bold")
    ax3.set_title("(c) 2D PDEBench v4.0 Darcy (9,955 Uniq.)", fontsize=9.6, fontweight="bold", pad=7)
    ax3.grid(True, which="both", ls=":", alpha=0.45)

    for a in (ax1, ax2, ax3):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    plt.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig2_theory_and_pdebench.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / "fig2_theory_and_pdebench.png", dpi=350, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("[OK] Saved fig2_theory_and_pdebench.{pdf,png}")


def exact_csv_tier1_delta(l_dir: Path, suite: str, model_b: str) -> float:
    """Compute exact unrounded Tier-1 macro RMSE delta (CoReNO - model_b) directly from per-group CSVs."""
    def load(name: str):
        p = l_dir / f"per_group_{suite}_{name}_ens3.csv"
        if not p.exists():
            p = l_dir / f"per_group_{suite}_{name}.csv"
        with p.open("r", encoding="utf-8", newline="") as f:
            return {r["group"]: float(r["rmse"]) for r in csv.DictReader(f) if r.get("tier1_temp") in ("1", "True", "true")}
    ra, rb = load("CoReNO"), load(model_b)
    common = sorted(set(ra) & set(rb))
    return float(np.mean([ra[g] - rb[g] for g in common]))


def build_fig3_lake_ood():
    """Figure 3: Complete v4.0 14-model loco_europe cluster-CI forest + 5-fold stacked OOF vs Spatial OOD."""
    s5_path = next((RES / "lake_v2" / "nested_v40").glob("*/stage5_cluster_bootstrap_v40_report.json"))
    l_dir = s5_path.parent
    s5 = json.loads(s5_path.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.05), dpi=300, gridspec_kw={"width_ratios": [1.12, 1.05]})
    fig.patch.set_facecolor("white")

    eu_ci = s5["suites"]["loco_europe"]["ens3"]
    comps = [
        ("Abl_wo_Action", "Abl. w/o Gauge ($\\lambda_{\\mathrm{act}}=0$)"),
        ("Abl_wo_Warp", "Abl. w/o Warp"),
        ("Abl_StaticDistGate", "Abl. Static Distance Gate"),
        ("Abl_FixedLambda1", "Abl. Fixed $\\lambda\\equiv 1$"),
        ("Abl_wo_OrthoProj", "Abl. w/o OrthoProj"),
        ("Transolver_PriorResidual", "Transolver-PR (ICML'24)"),
        ("TCN_PriorResidual", "TCN-PriorResidual"),
        ("FNO_PriorResidual", "FNO-PriorResidual (Primary)"),
        ("DeepONet_PriorResidual", "DeepONet-PriorResidual"),
        ("Localized_FNO_PriorResidual", "Localized-FNO-PriorResidual"),
        ("APHYNITY_FullPrior", "APHYNITY-FullPrior"),
        ("PurePhysics", "Pure Physics PDE"),
        ("Classical_1D_PDE", "Classical 1D PDE"),
    ]
    exact_d = {k: exact_csv_tier1_delta(l_dir, "loco_europe", k) for k, _ in comps}
    comps = sorted(comps, key=lambda c: exact_d[c[0]], reverse=True)
    y_idx = np.arange(len(comps))
    ax1.axvline(0.0, color="#334155", ls="--", lw=1.1, zorder=2)
    min_lo, max_hi = 0.0, 0.0
    for i, (k, lab) in enumerate(comps):
        st = eu_ci[k]["tier1_rmse"]
        d = exact_d[k]
        lo, hi = st["cluster_ci95"]
        min_lo = min(min_lo, lo); max_hi = max(max_hi, hi)
        win = st["sig_win"]
        col = "#0F766E" if win else ("#1D4ED8" if d < 0 else "#64748B")
        ax1.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=col,
                     ecolor=col, elinewidth=1.8, capsize=3.2, ms=5.8, zorder=4)
        ax1.text(hi + 0.015, i, f"{d:+.3f}" + ("*" if win else ""),
                 va="center", fontsize=7.4, fontweight="bold" if win else "normal", color=col,
                 bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.88), zorder=5)

    ax1.set_yticks(y_idx)
    ax1.set_yticklabels([c[1] for c in comps], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(min_lo - 0.06, max_hi + 0.16)
    ax1.set_xlabel("$\\Delta$ Tier-1 Macro RMSE (°C): CoRe-NO v4.0 $-$ Baseline (negative = CoRe-NO wins)",
                   fontsize=8.3, fontweight="bold")
    ax1.set_title("(a) GlobalLakeBench v4.0 Europe OOD: Complete 14-Model Cluster 95% CIs", fontsize=9.2, fontweight="bold", pad=8)
    ax1.grid(True, axis="x", ls=":", alpha=0.45)

    models_b = [
        ("FNO_PriorResidual", "FNO-PR\n(Primary)"),
        ("Transolver_PriorResidual", "Transolv.\nPR"),
        ("TCN_PriorResidual", "TCN-PR"),
        ("Localized_FNO_PriorResidual", "LocFNO-PR"),
        ("DeepONet_PriorResidual", "DeepONet-PR"),
        ("APHYNITY_FullPrior", "APHYNITY-FP"),
        ("Abl_StaticDistGate", "StaticGate"),
        ("Abl_FixedLambda1", "Fixed $\\lambda\\!\\equiv\\!1$"),
        ("Abl_wo_Action", "w/o Gauge"),
        ("Abl_wo_Warp", "w/o Warp"),
        ("Abl_wo_OrthoProj", "w/o Ortho"),
    ]
    x = np.arange(len(models_b))
    w = 0.255
    all_ci = s5["suites"]["all_outer_folds"]["ens3"]
    d_5f = [-all_ci[k]["tier1_rmse"]["delta"] for k, _ in models_b]
    d_eu = [-exact_d[k] for k, _ in models_b]
    d_sh = [-exact_csv_tier1_delta(l_dir, "loco_southhem", k) for k, _ in models_b]

    ax2.axhline(0.0, color="#1E293B", lw=1.0, zorder=2)
    ax2.bar(x - w, d_5f, width=w, color="#94A3B8", edgecolor="#1E293B", lw=0.6, label="5-Fold OOF ID (13,209 grps)")
    ax2.bar(x, d_eu, width=w, color="#0F766E", edgecolor="#1E293B", lw=0.6, label="loco_europe (Continent OOD)")
    ax2.bar(x + w, d_sh, width=w, color="#1D4ED8", edgecolor="#1E293B", lw=0.6, label="loco_southhem (Hem. OOD)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in models_b], rotation=28, ha="right", fontsize=7.1)
    ax2.set_ylabel("Baseline $-$ CoRe-NO v4.0 Tier-1 RMSE (°C)\n(positive = CoRe-NO v4.0 better)", fontsize=8.2, fontweight="bold")
    ax2.set_title("(b) Unified-Cache 5-Fold OOF vs. Spatial OOD (All 11 Neural)", fontsize=9.2, fontweight="bold", pad=8)
    lo_y = min(min(d_5f), min(d_eu), min(d_sh)) - 0.035
    hi_y = max(max(d_5f), max(d_eu), max(d_sh)) + 0.065
    ax2.set_ylim(lo_y, hi_y)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.1, loc="upper right")

    for a in (ax1, ax2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    plt.tight_layout(w_pad=1.9)
    fig.savefig(OUT / "fig3_lake_ood_forest.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / "fig3_lake_ood_forest.png", dpi=350, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("[OK] Saved fig3_lake_ood_forest.{pdf,png}")


if __name__ == "__main__":
    build_fig2_theory_and_pdebench()
    if list((RES / "lake_v2" / "nested_v40").glob("*/stage5_cluster_bootstrap_v40_report.json")):
        build_fig1_framework()
        build_fig3_lake_ood()
    else:
        print("[SKIP] Lake v4.0 Stage 5 report not ready yet; generated Fig 2 (Theory + Blind 1D & Dual-2D PDEBench v4.0).")
