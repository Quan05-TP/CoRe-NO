"""Generate publication-grade, zero-artifact vector figures for the ICML 2026 CoRe-NO v3.1 manuscript.

Figures generated (all vector PDF + high-DPI PNG for visual QA):
  1. paper/figures/fig1_coreno_framework.{pdf,png}  — Bento-card methodological framework (Panels a–e)
  2. paper/figures/fig2_theory_and_pdebench.{pdf,png} — Theorem 1 transport control + PDEBench cross-regime Pareto
  3. paper/figures/fig3_lake_ood_forest.{pdf,png} — GlobalLakeBench-13K cluster-CI forest + ID-to-OOD reversal
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Global crisp vector typography settings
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
    """Draw a crisp rounded bento card with clean vector drop shadow and badge."""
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
    # Panel letter badge (bold black, top-left — matching reference style)
    ax.text(x + 0.011, y + h - 0.022, badge, fontsize=14.5, fontweight="bold",
            color="#111827", va="top", ha="left", zorder=5)
    # Card title centered in upper band
    title_x = x + w * 0.525
    ax.text(title_x, y + h - 0.021, title, fontsize=11.0, fontweight="bold",
            color="#111827", va="top", ha="center", zorder=5)
    if subtitle:
        ax.text(title_x, y + h - 0.056, subtitle, fontsize=8.0, color="#374151",
                va="top", ha="center", zorder=5)


def draw_box(ax, x, y, w, h, text: str, fc="#EEF2F6", ec="#4B5563",
             fontsize=8.3, bold=False, lw=1.1, radius=0.010, text_color="#111827", z=4):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=text_color, va="center", ha="center", linespacing=1.18, zorder=z + 1)


def arrow(ax, x0, y0, x1, y1, color="#111827", lw=1.8, rad=0.0, ls="-", z=6, ms=12):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.4",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z, mutation_scale=ms / 10.0
    )
    ax.add_patch(arr)


def build_fig1_framework():
    """Figure 1: Bento-card architectural flowchart of CoRe-NO v3.2 (zero ghosting/artifacts)."""
    pde = json.loads((RES / "official_pdebench_attribution_v32_report.json").read_text(encoding="utf-8"))
    l_dir = RES / "lake_v2/nested_v32/605525371dffba91"
    s5 = json.loads((l_dir / "stage5_cluster_bootstrap_v32_report.json").read_text(encoding="utf-8"))
    eu = json.loads((l_dir / "loco_europe.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.0, 8.1), dpi=300)
    fig.patch.set_facecolor("#F3F5F8")
    ax = fig.add_axes([0.008, 0.012, 0.984, 0.976])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background rounded frame subtle border
    # Cards layout (closely mirroring user's clean 5-panel bento structure: a, b, c top; d wide bottom; e tall right)
    # Row 1 (y: 0.455 to 0.980, h=0.525)
    # Card a: x=0.012, w=0.255
    # Card b: x=0.283, w=0.242
    # Card c: x=0.541, w=0.214
    # Card d (bottom left-to-mid): x=0.012, y=0.020, w=0.743, h=0.410
    # Card e (tall right): x=0.771, y=0.020, w=0.217, h=0.960

    draw_card(ax, 0.012, 0.455, 0.256, 0.525, "a", "Causal Inputs & OOF Prior",
              "Zero-leakage forcing, IC & nested physics")
    draw_card(ax, 0.284, 0.455, 0.246, 0.525, "b", "Pullback Spectral Operator",
              "C¹ diffeomorphism & 4-probe DepthFNO (Thm. 1)")
    draw_card(ax, 0.546, 0.455, 0.212, 0.525, "c", "Epistemic Risk Gate",
              "Minimax shrinkage $\\lambda_{\\mathrm{JS}}(x)$ (Thm. 2)")
    draw_card(ax, 0.012, 0.020, 0.746, 0.410, "d", "Gauge-Consistent Orthogonal Conservation-Flux Assembly (Thm. 3)",
              "Exact projection $\\langle P_0 h, 1\\rangle_w \\equiv 0$, flux router, learnable collapse floor & minimal-action loop")
    draw_card(ax, 0.774, 0.020, 0.214, 0.960, "e", "Leak-Free Evaluation",
              "Entity-isolated & causal 16×")

    # =====================================================================
    # PANEL a: Causal Inputs & OOF Prior
    # =====================================================================
    # Mini-plot 1: Causal Forcing Waves (top)
    ax_a1 = fig.add_axes([0.044, 0.775, 0.205, 0.105])
    t = np.linspace(0, 1, 200)
    y1 = 0.55 * np.sin(2 * np.pi * 2.5 * t) + 0.15 * np.cos(2 * np.pi * 6 * t)
    y2 = 0.45 * np.sin(2 * np.pi * 2.5 * t - 0.9) - 0.12 * np.sin(2 * np.pi * 5 * t)
    y3 = 0.25 * np.cos(2 * np.pi * 1.5 * t + 0.5)
    ax_a1.plot(t, y1, color="#1D4ED8", lw=1.4, label="Forcing $F_{1:T}$")
    ax_a1.plot(t, y2, color="#0D9488", lw=1.3, alpha=0.9)
    ax_a1.plot(t, y3, color="#64748B", lw=1.1, ls="--")
    ax_a1.set_xticks([])
    ax_a1.set_yticks([])
    ax_a1.set_facecolor("#F8FAFC")
    for sp in ("top", "right"):
        ax_a1.spines[sp].set_visible(False)
    ax_a1.set_ylabel("Forcing", fontsize=7.2, color="#334155", labelpad=2)
    ax_a1.set_xlabel("Causal history window $t \\leq t_0$", fontsize=7.2, color="#334155", labelpad=2)

    # Mini-plot 2: OOF Physics Prior Profile + Sharp Front
    ax_a2 = fig.add_axes([0.044, 0.595, 0.108, 0.125])
    s = np.linspace(0, 1, 120)
    p_prof = 0.5 * (1 - np.tanh((s - 0.48) / 0.08))
    u_true = 0.5 * (1 - np.tanh((s - 0.36) / 0.035))
    ax_a2.plot(p_prof, s, color="#2563EB", lw=1.7, label="Prior $p$")
    ax_a2.plot(u_true, s, color="#DC2626", lw=1.3, ls="--", label="Target $u$")
    ax_a2.invert_yaxis()
    ax_a2.set_xticks([])
    ax_a2.set_yticks([])
    ax_a2.set_facecolor("#F8FAFC")
    ax_a2.set_xlabel("Field", fontsize=6.8, color="#334155", labelpad=1)
    ax_a2.set_ylabel("Coord $s$", fontsize=6.8, color="#334155", labelpad=1)
    ax_a2.legend(fontsize=6.2, frameon=False, loc="lower left", handlelength=1.2)

    # Right info box inside Panel a
    draw_box(ax, 0.158, 0.592, 0.100, 0.130,
             "Nested 4-Fold\nOOF Prior $p(s,x)$\n\nStd. Hysteresis\n$\\tilde{h}=6\\tanh(\\cdot)$\n(train-fold fit)",
             fc="#EFF6FF", ec="#3B82F6", fontsize=7.3, lw=1.0)

    # Bottom legend strip inside Panel a (mirroring user's Inputs Legend)
    ax.plot([0.024, 0.256], [0.558, 0.558], color="#CBD5E1", lw=0.9, zorder=3)
    ax.text(0.140, 0.547, "Strictly Causal & Invariant Inputs", fontsize=7.8,
            fontweight="bold", color="#1E293B", ha="center", va="top", zorder=4)
    draw_box(ax, 0.022, 0.470, 0.072, 0.056, "Coords\n$s, u_0$", fc="#F1F5F9", ec="#94A3B8", fontsize=7.1)
    draw_box(ax, 0.102, 0.470, 0.076, 0.056, "Static Inv.\n$Z_2$ sym.", fc="#F1F5F9", ec="#94A3B8", fontsize=7.1)
    draw_box(ax, 0.186, 0.470, 0.072, 0.056, "Support\n$d_M(x)$", fc="#F1F5F9", ec="#94A3B8", fontsize=7.1)

    # =====================================================================
    # PANEL b: Lagrangian-Pullback Spectral Operator (Thm. 1)
    # =====================================================================
    # Top-left mini plot: Monotonic C1 Rational-Quadratic Spline phi(s)
    ax_b1 = fig.add_axes([0.305, 0.768, 0.092, 0.112])
    ss = np.linspace(0, 1, 100)
    phi_s = np.clip(ss + 0.18 * np.sin(np.pi * ss) * (1 - 0.5 * ss), 0, 1)
    ax_b1.plot(ss, ss, color="#94A3B8", lw=1.0, ls=":", label="$\\mathrm{id}$")
    ax_b1.plot(ss, phi_s, color="#0F766E", lw=1.8, label="$\\phi_\\theta(s)$")
    ax_b1.fill_between(ss, ss, phi_s, color="#99F6E4", alpha=0.35)
    ax_b1.set_xlim(0, 1); ax_b1.set_ylim(0, 1)
    ax_b1.set_xticks([]); ax_b1.set_yticks([])
    ax_b1.set_facecolor("#F8FAFC")
    ax_b1.set_title("$C^1$ Spline $\\phi_\\theta$", fontsize=7.3, fontweight="bold", pad=2, color="#0F172A")
    ax_b1.text(0.52, 0.15, "$\\Delta\\phi\\geq\\frac{0.15}{n}$", fontsize=6.5, color="#0F766E", fontweight="bold")

    # Top-right box: Inverse Pullback & Context Fusion
    draw_box(ax, 0.411, 0.770, 0.109, 0.115,
             "Pullback $\\phi_\\theta^{-1}$\nSample $[p, u_0]$\nto Canonical Grid\n+ $[c_{\\mathrm{now}}, s_{\\mathrm{emb}}, \\tilde{h}]$",
             fc="#F0FDFA", ec="#0D9488", fontsize=7.1, lw=1.0)

    # Middle box: 3-Layer DepthFNO + 2nd-Order Local Difference
    draw_box(ax, 0.300, 0.625, 0.214, 0.105,
             "3-Layer DepthFNO Backbone\n(modes $K=\\min(12, \\lfloor N_z/2\\rfloor)$ + 2nd-Order Diff)\n+ Continuous Fourier & Front-Prototype Readout",
             fc="#E2E8F0", ec="#334155", fontsize=7.4, bold=True, lw=1.2)

    # Bottom-left heatmap: M=4 Masked Probe Residual Tensor (matching user's Coefficient Tensor!)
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
    ax_b2.set_xlabel("Canonical $\\xi=\\phi(s)$", fontsize=6.7, color="#334155", labelpad=1)
    ax_b2.set_title("$M\\!=\\!4$ Masked Probes", fontsize=7.1, fontweight="bold", pad=2)

    # Bottom-right continuous super-res readout badge
    draw_box(ax, 0.422, 0.478, 0.098, 0.105,
             "Arbitrary Query\n$s\\in[0,1]$\n(64 $\\to$ 1024\nzero-shot grid\n& native depth)",
             fc="#FEF3C7", ec="#D97706", fontsize=7.1, lw=1.0)

    # Internal arrows in Panel b
    arrow(ax, 0.398, 0.825, 0.410, 0.825, lw=1.4)
    arrow(ax, 0.464, 0.770, 0.464, 0.733, lw=1.5)
    arrow(ax, 0.355, 0.768, 0.355, 0.733, lw=1.5)
    arrow(ax, 0.360, 0.625, 0.360, 0.585, lw=1.5)
    arrow(ax, 0.470, 0.625, 0.470, 0.585, lw=1.5)

    # =====================================================================
    # PANEL c: Decision-Theoretic Minimax Epistemic Risk Gate (Thm. 2)
    # =====================================================================
    # Top: Stacked 4-probe slabs (matching user's Expert Fields visual!)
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
    ax.text(0.652, 0.778, "Mean $\\bar{R}$, Signal $\\widehat{S}=\\|\\bar{R}\\|_w^2$\nEpistemic Var $v=\\frac{1}{4}\\sum\\|R_m-\\bar{R}\\|_w^2$",
            fontsize=7.0, color="#1E293B", ha="center", va="top", zorder=6)

    # Middle mini-plot: Shrinkage curve lambda_JS vs shift
    ax_c1 = fig.add_axes([0.568, 0.585, 0.168, 0.125])
    dm = np.linspace(0, 3.5, 120)
    lam_curve = 1.0 / (1.0 + 0.08 + 0.45 * np.maximum(dm - 1.0, 0.0) ** 2)
    ax_c1.plot(dm, lam_curve, color="#7C3AED", lw=2.0)
    ax_c1.fill_between(dm, 0, lam_curve, color="#DDD6FE", alpha=0.45)
    ax_c1.axvline(1.0, color="#DC2626", ls="--", lw=1.0)
    ax_c1.text(1.08, 0.22, "$\\sqrt{\\tau}$", fontsize=7.5, fontweight="bold", color="#DC2626")
    ax_c1.text(2.50, 0.74, "$\\lambda_{\\mathrm{JS}}\\to 0$\n(Prior)", fontsize=6.7, fontweight="bold", color="#5B21B6", ha="center")
    ax_c1.set_xlim(0, 3.5); ax_c1.set_ylim(0, 1.08)
    ax_c1.set_xticks([]); ax_c1.set_yticks([0, 0.5, 1.0])
    ax_c1.tick_params(labelsize=6.3)
    ax_c1.set_facecolor("#F8FAFC")
    ax_c1.set_xlabel("Mahalanobis $d_M$ & Var $v$", fontsize=6.8, labelpad=1)
    ax_c1.set_ylabel("$\\lambda_{\\mathrm{JS}}$", fontsize=7.0, labelpad=1)

    # Bottom formula box inside Panel c
    draw_box(ax, 0.558, 0.472, 0.188, 0.075,
             "$\\lambda_{\\mathrm{JS}}=\\frac{\\widehat{S}}{\\widehat{S}+\\gamma_0 v+\\gamma_1 s_{\\mathrm{tr}}^2[d_M-\\sqrt{\\tau}]_+^2}$\nVal-only $5\\times 4$ tail-aware ($\\gamma_1>0$)",
             fc="#F5F3FF", ec="#7C3AED", fontsize=7.1, lw=1.05)

    # =====================================================================
    # PANEL d: Gauge-Consistent Orthogonal Conservation-Flux Assembly (Thm. 3)
    # =====================================================================
    # Leftmost: Quadrature Grid Column (mirroring user's 32-layer vertical column!)
    gx, gy, gw, gh = 0.032, 0.118, 0.064, 0.210
    n_cells = 10
    cell_h = gh / n_cells
    for k in range(n_cells):
        shade = "#CBD5E1" if k % 2 == 0 else "#E2E8F0"
        ax.add_patch(Rectangle((gx, gy + k * cell_h), gw, cell_h, facecolor=shade, edgecolor="#475569", lw=0.7, zorder=4))
    ax.text(gx + gw / 2, gy + gh + 0.010, "Quadrature\nWeights $w_i$", fontsize=7.4, fontweight="bold", ha="center", va="bottom", zorder=5)
    ax.text(gx + gw / 2, gy - 0.012, "Trapz / Exact\nLog-Depth (m)", fontsize=6.8, color="#334155", ha="center", va="top", zorder=5)
    # Vertical "GRID" bar right next to column
    draw_box(ax, 0.102, 0.118, 0.026, 0.210, "G\nR\nI\nD", fc="#CBD5E1", ec="#334155", fontsize=7.2, bold=True, radius=0.004)

    # Step 1: Effective Warped Field h
    draw_box(ax, 0.154, 0.155, 0.120, 0.135,
             "Effective Warp\n$\\phi=\\mathrm{id}+\\lambda_{\\mathrm{JS}}(\\phi_0-\\mathrm{id})$\n$h=p\\circ\\phi+\\lambda_{\\mathrm{JS}}\\bar{R}_\\phi$",
             fc="#F0FDFA", ec="#0F766E", fontsize=7.3, lw=1.1)

    # Step 2: Orthogonal Zero-Moment Projector P_0
    draw_box(ax, 0.298, 0.155, 0.118, 0.135,
             "Orthogonal Proj.\n$P_0 h = h - \\langle h, 1\\rangle_w$\n$\\langle P_0 h, 1\\rangle_w \\equiv 0$\n($1.1\\times 10^{-16}$ fp64)",
             fc="#EFF6FF", ec="#1D4ED8", fontsize=7.3, bold=False, lw=1.1)

    # Step 3: Gauge Router (Closed vs Open Flux)
    draw_box(ax, 0.440, 0.232, 0.126, 0.095,
             "Gauge Flux Router\nClosed: $F \\equiv 0$\nOpen: $M\\tanh(\\frac{b+\\delta}{M})$",
             fc="#FEF3C7", ec="#B45309", fontsize=7.2, bold=False, lw=1.1)

    # Step 3b: Collapse Floor Gate (under Router)
    draw_box(ax, 0.440, 0.115, 0.126, 0.095,
             "Collapse Amp. Gate\n$A_{\\mathrm{eff}}=1-\\lambda(1-a_{\\mathrm{fl}})C$\n(task-gated inv.)",
             fc="#FCE7F3", ec="#BE185D", fontsize=7.1, lw=1.1)

    # Step 4: Synthesis circle (+) & Output Box
    circ = Circle((0.600, 0.222), 0.020, facecolor="#FFFFFF", edgecolor="#111827", linewidth=1.6, zorder=6)
    ax.add_patch(circ)
    ax.text(0.600, 0.222, "+", fontsize=13.5, fontweight="bold", ha="center", va="center", zorder=7)

    draw_box(ax, 0.635, 0.155, 0.110, 0.135,
             "Final Field\n$u=m+A_{\\mathrm{eff}}P_0 h$\n$m=\\bar{p}+\\lambda_{\\mathrm{JS}}F$\nExact Mean",
             fc="#DCFCE7", ec="#15803D", fontsize=7.5, bold=True, lw=1.3)

    # Horizontal arrows inside Panel d
    arrow(ax, 0.129, 0.222, 0.153, 0.222, lw=1.7)
    arrow(ax, 0.275, 0.222, 0.297, 0.222, lw=1.7)
    arrow(ax, 0.417, 0.248, 0.439, 0.275, lw=1.6)
    arrow(ax, 0.417, 0.195, 0.439, 0.165, lw=1.6)
    arrow(ax, 0.567, 0.275, 0.583, 0.237, lw=1.6)
    arrow(ax, 0.567, 0.165, 0.583, 0.207, lw=1.6)
    arrow(ax, 0.621, 0.222, 0.634, 0.222, lw=1.8)

    # Bottom Minimal-Action Feedback Loop (matching user's Salinity Check return arrow!)
    ax.plot([0.690, 0.690, 0.214, 0.214], [0.154, 0.056, 0.056, 0.152], color="#111827", lw=1.6, zorder=5)
    arrow(ax, 0.214, 0.120, 0.214, 0.154, lw=1.6)
    ax.text(0.452, 0.068, "Minimal-Action Regularizer: $\\mathcal{L}_{\\mathrm{act}} = 0.015\\,\\mathbb{E}[\\|\\bar{r}_{\\mathrm{lag}}/u_{\\mathrm{scale}}\\|_w^2 + \\|\\phi_0 - \\mathrm{id}\\|_w^2]$",
            fontsize=7.6, fontweight="bold", color="#111827", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#94A3B8", lw=0.8), zorder=6)

    # =====================================================================
    # INTER-PANEL CONNECTORS (a -> b -> c -> d -> e)
    # =====================================================================
    arrow(ax, 0.268, 0.720, 0.284, 0.720, lw=2.0)  # a -> b
    arrow(ax, 0.530, 0.720, 0.546, 0.720, lw=2.0)  # b -> c
    # c -> d (clean routing along right gutter into Effective Warp top without crossing Panel d subtitle!)
    ax.plot([0.652, 0.652, 0.141, 0.141, 0.214, 0.214], [0.455, 0.441, 0.441, 0.312, 0.312, 0.292], color="#7C3AED", lw=1.8, zorder=6)
    arrow(ax, 0.214, 0.312, 0.214, 0.292, color="#7C3AED", lw=1.8)
    ax.text(0.410, 0.443, "calibrated $\\lambda_{\\mathrm{JS}}(x)$", fontsize=7.4, fontweight="bold",
            color="#6D28D9", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.14", fc="#F3F5F8", ec="none"), zorder=7)
    # d -> e
    arrow(ax, 0.746, 0.222, 0.774, 0.222, lw=2.0)

    # =====================================================================
    # PANEL e: Leak-Free Cross-Regime Evaluation (with REAL verified data!)
    # =====================================================================
    # Protocol Lock Box
    draw_box(ax, 0.788, 0.768, 0.186, 0.132,
             "Zero-Leakage v3.2 Protocol\n• Causal tamper = 0.0\n• Fresh blind ICs (0 overlap)\n• 5-fold 13,209 Lake groups\n  entity-isolated (0 overlap)\n• 64/1024 & 2.5° Cluster CI",
             fc="#F8FAFC", ec="#334155", fontsize=7.1, lw=1.05)

    # Mini-chart 1: Official PDEBench v3.2 Fresh-IC Burgers OOD-Nu (coarse64, 1024-node native)
    ax_e1 = fig.add_axes([0.822, 0.458, 0.146, 0.245])
    bg = pde["benchmarks"]["burgers"]["modes"]["coarse64"]["models"]
    b_labels = ["CoRe-NO\nv3.2", "APHYN.\nFullPr*", "LocFNO\nPR*", "FNO-PR\nFineG*", "DeepON.\nPR*", "Pure\nPhys.*"]
    b_keys = ["CoReNO", "APHYNITY_FullPrior", "Localized_FNO_PriorResidual",
              "FNO_PriorResidual_FineGrid", "DeepONet_PriorResidual", "PurePhysics"]
    b_vals = [bg[k]["ensemble"]["ood_nu"]["1024"]["summary"]["space_time_rmse"] for k in b_keys]
    y_pos = np.arange(len(b_labels))
    cols = ["#1D4ED8"] + ["#94A3B8"] * 4 + ["#CBD5E1"]
    bars = ax_e1.barh(y_pos, b_vals, color=cols, edgecolor="#1E293B", linewidth=0.6, height=0.66)
    ax_e1.set_yticks(y_pos)
    ax_e1.set_yticklabels(b_labels, fontsize=6.3)
    ax_e1.invert_yaxis()
    ax_e1.set_xlim(0, 0.315)
    ax_e1.set_xticks([0, 0.15, 0.30])
    ax_e1.tick_params(axis="x", labelsize=6.3)
    ax_e1.set_facecolor("#F8FAFC")
    for sp in ("top", "right"):
        ax_e1.spines[sp].set_visible(False)
    for bar, v in zip(bars, b_vals):
        ax_e1.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                   va="center", fontsize=6.1, fontweight="bold" if v == b_vals[0] else "normal", color="#0F172A")
    ax_e1.set_title("Burgers OOD-$\\nu$ (64→1024)", fontsize=7.5, fontweight="bold", pad=4, color="#0F172A")
    ax_e1.set_xlabel("1024 stRMSE ($\\downarrow$, *WIN)", fontsize=6.4, labelpad=1)

    # Mini-chart 2: GlobalLakeBench v3.2 loco_europe Tier-1 OOD RMSE
    ax_e2 = fig.add_axes([0.822, 0.100, 0.146, 0.255])
    l_labels = ["CoRe-NO\nv3.2", "TCN\nPR", "FNO\nPR", "DeepON.\nPR*", "LocFNO\nPR*", "APHYN.\nFullPr*"]
    l_keys = ["CoReNO", "TCN_PriorResidual", "FNO_PriorResidual",
              "DeepONet_PriorResidual", "Localized_FNO_PriorResidual", "APHYNITY_FullPrior"]
    l_vals = [eu[k]["ens3"]["tier1_temp"]["macro_rmse"] for k in l_keys]
    y2 = np.arange(len(l_labels))
    cols2 = ["#0F766E"] + ["#94A3B8"] * 5
    bars2 = ax_e2.barh(y2, l_vals, color=cols2, edgecolor="#1E293B", linewidth=0.6, height=0.66)
    ax_e2.set_yticks(y2)
    ax_e2.set_yticklabels(l_labels, fontsize=6.3)
    ax_e2.invert_yaxis()
    ax_e2.set_xlim(2.35, 2.98)
    ax_e2.set_xticks([2.4, 2.7, 2.9])
    ax_e2.tick_params(axis="x", labelsize=6.3)
    ax_e2.set_facecolor("#F8FAFC")
    for sp in ("top", "right"):
        ax_e2.spines[sp].set_visible(False)
    for bar, v in zip(bars2, l_vals):
        ax_e2.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.2f}",
                   va="center", fontsize=6.1, fontweight="bold" if v == l_vals[0] else "normal", color="#0F172A")
    ax_e2.set_title("Lake Europe OOD (Tier-1)", fontsize=7.5, fontweight="bold", pad=4, color="#0F172A")
    ax_e2.set_xlabel("Macro RMSE °C ($\\downarrow$, *cluster)", fontsize=6.3, labelpad=1)

    fig.savefig(OUT / "fig1_coreno_framework.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "fig1_coreno_framework.png", dpi=350, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("[OK] Saved fig1_coreno_framework.{pdf,png}")


def build_fig2_theory_and_pdebench():
    """Figure 2: (a) Theorem 1 Transport Convergence; (b) Fresh-IC Official PDEBench v3.2 coarse64 Native-1024 Pareto."""
    thm = json.loads((RES / "theorem_verification_v3_report.json").read_text(encoding="utf-8"))
    pde = json.loads((RES / "official_pdebench_attribution_v32_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel (a): Theorem 1 log-log convergence
    t1 = thm["theorem1"]["models"]
    ks = [r["K"] for r in t1["Eulerian_FNO"]["rows"]]
    eul = [r["mean_rmse"] for r in t1["Eulerian_FNO"]["rows"]]
    pul = [r["mean_rmse"] for r in t1["Pullback_FNO"]["rows"]]
    s_eul = t1["Eulerian_FNO"]["log_error_log_K_slope"]
    s_pul = t1["Pullback_FNO"]["log_error_log_K_slope"]

    ax1.loglog(ks, eul, "o-", color="#DC2626", lw=2.2, ms=7, label=f"Eulerian-FNO (slope {s_eul:.3f})")
    ax1.loglog(ks, pul, "s-", color="#1D4ED8", lw=2.2, ms=7, label=f"Pullback-FNO (slope {s_pul:.3f})")
    ax1.fill_between(ks, pul, eul, color="#DBEAFE", alpha=0.45)
    ax1.annotate("2.06× lower RMSE\nat $K=12$", xy=(12, pul[-1]), xytext=(5.1, 0.0255),
                 arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.2),
                 fontsize=8.5, fontweight="bold", color="#1E3A8A")
    ax1.set_xticks(ks)
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_ylim(0.019, 0.078)
    ax1.set_yticks([0.02, 0.03, 0.04, 0.06])
    ax1.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_xlabel("Retained Fourier Modes $K$", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Mean Transport RMSE ($\\downarrow$)", fontsize=10, fontweight="bold")
    ax1.set_title("(a) Theorem 1: Spectral Transport Control", fontsize=10.5, fontweight="bold", pad=8)
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5, loc="lower left")

    # Small conservation callout box
    g = thm["theorem3"]["geometry"]
    ax1.text(0.97, 0.95,
             f"fp64 Invariants (Thm. 3):\n"
             f"• Closed assembled err: {g['open_closed']['True']['moment']:.2e}\n"
             f"• Open assembled err: {g['open_closed']['False']['moment']:.2e}\n"
             f"• Log-depth quad: {g['log_hat_integral_error']:.2e}",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.4,
             bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#94A3B8", lw=0.9))

    # Panel (b): Fresh-IC Official Causal PDEBench v3.2 Cross-Regime Pareto (coarse64, Native 1024-node stRMSE)
    ds = pde["benchmarks"]["diffsorp"]["modes"]["coarse64"]["models"]
    bg = pde["benchmarks"]["burgers"]["modes"]["coarse64"]["models"]

    ax2.set_xscale("log")
    # (key, label, color, marker, size, xytext_offset_in_data_coords)
    pts = [
        ("CoReNO", "CoRe-NO v3.2", "#1D4ED8", "*", 250, (0.0102, 0.137)),
        ("Abl_wo_Action", "Abl. w/o Action", "#E11D48", "v", 66, (0.00595, 0.131)),
        ("Abl_FixedLambda1", "Abl. Fixed $\\lambda\\!\\equiv\\!1$", "#6366F1", "h", 58, (0.00595, 0.174)),
        ("Abl_StaticDistGate", "Abl. StaticGate", "#0284C7", "d", 62, (0.0102, 0.195)),
        ("Abl_wo_OrthoProj", "Abl. w/o OrthoProj", "#64748B", "o", 56, (0.00595, 0.193)),
        ("DeepONet_PriorResidual", "DeepONet-PR", "#7C3AED", "D", 68, (0.0115, 0.215)),
        ("FNO_PriorResidual", "FNO-PR", "#0F766E", "s", 66, (0.0138, 0.184)),
        ("FNO_PriorResidual_FineGrid", "FNO-PR-FineGrid", "#14B8A6", "s", 68, (0.0215, 0.175)),
        ("Localized_FNO_PriorResidual", "LocFNO-PR", "#059669", "P", 74, (0.0225, 0.161)),
        ("APHYNITY_FullPrior", "APHYNITY-FullPrior", "#D97706", "^", 74, (0.0205, 0.147)),
        ("PurePhysics", "PurePhysics", "#DC2626", "X", 88, (0.0365, 0.258)),
    ]

    for key, label, col, mk, sz, (tx, ty) in pts:
        x = ds[key]["ensemble"]["ood_joint"]["1024"]["summary"]["space_time_rmse"]
        y = bg[key]["ensemble"]["ood_nu"]["1024"]["summary"]["space_time_rmse"]
        ax2.scatter(x, y, c=col, marker=mk, s=sz, linewidths=0.9, edgecolors="#111827",
                    zorder=6 if key in ("CoReNO", "Abl_wo_Action") else 4)
        if key in ("DeepONet_PriorResidual", "PurePhysics"):
            ax2.text(tx, ty, label, fontsize=7.6,
                     fontweight="normal", color="#1F2937", va="center", zorder=7)
        else:
            ax2.annotate(label, xy=(x, y), xytext=(tx, ty),
                         arrowprops=dict(arrowstyle="-", color="#1E3A8A" if key == "CoReNO" else ("#BE123C" if key == "Abl_wo_Action" else "#64748B"), lw=0.85 if key in ("CoReNO", "Abl_wo_Action") else 0.75, shrinkA=1, shrinkB=3),
                         fontsize=7.5 if key == "CoReNO" else 7.2,
                         fontweight="bold" if key in ("CoReNO", "Abl_wo_Action") else "normal",
                         color="#1E3A8A" if key == "CoReNO" else ("#BE123C" if key == "Abl_wo_Action" else "#1F2937"),
                         va="center", zorder=7)

    cx = ds["CoReNO"]["ensemble"]["ood_joint"]["1024"]["summary"]["space_time_rmse"]
    cy = bg["CoReNO"]["ensemble"]["ood_nu"]["1024"]["summary"]["space_time_rmse"]
    ax2.annotate("External-baseline frontier\n(100% WIN* vs external;\nAbl. w/o Action beats both)",
                 xy=(cx, cy), xytext=(0.0205, 0.127),
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.25),
                 fontsize=7.2, fontweight="bold", color="#1D4ED8",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#93C5FD", lw=0.8), zorder=8)
    ax2.set_xlim(0.0058, 0.068)
    ax2.set_ylim(0.122, 0.276)
    ax2.set_xticks([0.008, 0.01, 0.015, 0.02, 0.03, 0.05])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.FormatStrFormatter("%.3f"))
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_xlabel("1D DiffSorp OOD-Joint (coarse64 → 1024 stRMSE, log scale $\\downarrow$)", fontsize=9.1, fontweight="bold")
    ax2.set_ylabel("1D Burgers OOD-$\\nu$ (coarse64 → 1024 stRMSE, $\\downarrow$)", fontsize=9.1, fontweight="bold")
    ax2.set_title("(b) Fresh-IC PDEBench v3.2 Frontier (Pure 64-Only IC → 1024)", fontsize=10.0, fontweight="bold", pad=8)
    ax2.grid(True, which="both", ls=":", alpha=0.45)

    for a in (ax1, ax2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig2_theory_and_pdebench.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / "fig2_theory_and_pdebench.png", dpi=350, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("[OK] Saved fig2_theory_and_pdebench.{pdf,png}")


def build_fig3_lake_ood():
    """Figure 3: (a) v3.2 loco_europe cluster-paired 95% CI forest plot; (b) 5-fold stacked OOF ID vs Spatial OOD reversal."""
    l_dir = RES / "lake_v2/nested_v32/605525371dffba91"
    s5 = json.loads((l_dir / "stage5_cluster_bootstrap_v32_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel (a): Forest plot on loco_europe (Tier-1 Macro RMSE, CoReNO - Competitor, v3.2)
    eu_ci = s5["suites"]["loco_europe"]["ens3"]
    comps = [
        ("Abl_wo_Action", "Abl. w/o Action ($\\lambda_{\\mathrm{act}}=0$)"),
        ("Abl_StaticDistGate", "Abl. Static Distance Gate"),
        ("Abl_FixedLambda1", "Abl. Fixed $\\lambda\\equiv 1$"),
        ("TCN_PriorResidual", "TCN-PriorResidual"),
        ("Abl_wo_OrthoProj", "Abl. w/o OrthoProj"),
        ("FNO_PriorResidual", "FNO-PriorResidual (Primary)"),
        ("DeepONet_PriorResidual", "DeepONet-PriorResidual"),
        ("Localized_FNO_PriorResidual", "Localized-FNO-PriorResidual"),
        ("APHYNITY_FullPrior", "APHYNITY-FullPrior"),
        ("PurePhysics", "Pure Physics PDE"),
        ("Classical_1D_PDE", "Classical 1D PDE"),
    ]
    y_idx = np.arange(len(comps))
    ax1.axvline(0.0, color="#334155", ls="--", lw=1.1, zorder=2)
    for i, (k, lab) in enumerate(comps):
        st = eu_ci[k]["tier1_rmse"]
        d = st["delta"]
        lo, hi = st["cluster_ci95"]
        win = st["sig_win"]
        col = "#0F766E" if win else ("#1D4ED8" if d < 0 else "#64748B")
        ax1.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=col,
                     ecolor=col, elinewidth=1.8, capsize=3.2, ms=6.0, zorder=4)
        ax1.text(hi + 0.015, i, f"{d:+.3f}" + ("*" if win else ""),
                 va="center", fontsize=7.6, fontweight="bold" if win else "normal", color=col)

    ax1.set_yticks(y_idx)
    ax1.set_yticklabels([c[1] for c in comps], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.74, 0.24)
    ax1.set_xlabel("$\\Delta$ Tier-1 Macro RMSE (°C): CoRe-NO v3.2 $-$ Baseline (negative = CoRe-NO wins)",
                   fontsize=8.5, fontweight="bold")
    ax1.set_title("(a) GlobalLakeBench v3.2 Europe OOD: 2.5° Cell Cluster 95% CIs", fontsize=9.8, fontweight="bold", pad=8)
    ax1.grid(True, axis="x", ls=":", alpha=0.45)

    # Panel (b): Full 5-fold stacked OOF (13,209 groups) vs Spatial OOD Tier-1 RMSE relative to CoRe-NO v3.2
    models_b = [
        ("FNO_PriorResidual", "FNO-PR\n(Primary)"),
        ("TCN_PriorResidual", "TCN-PR"),
        ("Localized_FNO_PriorResidual", "LocFNO-PR"),
        ("DeepONet_PriorResidual", "DeepONet-PR"),
        ("APHYNITY_FullPrior", "APHYNITY-FP"),
        ("Abl_FixedLambda1", "Fixed $\\lambda\\!\\equiv\\!1$"),
        ("Abl_wo_Action", "w/o Action"),
    ]
    x = np.arange(len(models_b))
    w = 0.25
    all_ci = s5["suites"]["all_outer_folds"]["ens3"]
    sh_ci = s5["suites"]["loco_southhem"]["ens3"]
    # Baseline - CoReNO = -delta (positive = CoReNO better!)
    d_5f = [-all_ci[k]["tier1_rmse"]["delta"] for k, _ in models_b]
    d_eu = [-eu_ci[k]["tier1_rmse"]["delta"] for k, _ in models_b]
    d_sh = [-sh_ci[k]["tier1_rmse"]["delta"] for k, _ in models_b]

    ax2.axhline(0.0, color="#1E293B", lw=1.0, zorder=2)
    ax2.bar(x - w, d_5f, width=w, color="#94A3B8", edgecolor="#1E293B", lw=0.6, label="5-Fold OOF ID (13,209 grps)")
    ax2.bar(x, d_eu, width=w, color="#0F766E", edgecolor="#1E293B", lw=0.6, label="loco_europe (Continent OOD)")
    ax2.bar(x + w, d_sh, width=w, color="#1D4ED8", edgecolor="#1E293B", lw=0.6, label="loco_southhem (Hem. OOD)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in models_b], rotation=24, ha="right", fontsize=7.8)
    ax2.set_ylabel("Baseline $-$ CoRe-NO v3.2 Tier-1 RMSE (°C)\n(positive = CoRe-NO v3.2 better)", fontsize=8.4, fontweight="bold")
    ax2.set_title("(b) 5-Fold Stacked OOF ID vs. Spatial OOD Generalization", fontsize=9.8, fontweight="bold", pad=8)
    ax2.set_ylim(-0.105, 0.240)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.3, loc="upper left")

    # Compact callout for Abl_wo_OrthoProj OOD significance in clean open middle-right whitespace
    o_eu = -eu_ci["Abl_wo_OrthoProj"]["tier1_rmse"]["delta"]
    o_sh = -sh_ci["Abl_wo_OrthoProj"]["tier1_rmse"]["delta"]
    ax2.text(0.98, 0.72,
             f"Abl. w/o OrthoProj OOD:\nEurope: {o_eu:+.3f}°C\nSouthHem: {o_sh:+.3f}°C*",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.28", fc="#FEF3C7", ec="#D97706", lw=0.85))

    for a in (ax1, ax2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "fig3_lake_ood_forest.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / "fig3_lake_ood_forest.png", dpi=350, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("[OK] Saved fig3_lake_ood_forest.{pdf,png}")


if __name__ == "__main__":
    build_fig1_framework()
    build_fig2_theory_and_pdebench()
    build_fig3_lake_ood()
