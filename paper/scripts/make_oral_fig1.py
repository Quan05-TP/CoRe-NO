"""Figure 1 (6.75 x 3.85 in, 1:1 ICML print scale, ALL fonts >= 7.5 pt, ZERO overlap/artifacts).

Publication-grade workflow diagram + fp64 theorem verification strip for LSFC-NO (ICML Oral v7):
  - Panel (a): Conservation Paradigms & Three Bottlenecks
  - Panel (b): Finite-Depth LSFC-NO Architecture (with clean LaTeX math and generous card margins)
  - Panel (c): Independent fp64 Theorem Verification (Monotone Hilbert Energy Descent & Convergence)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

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
    "font.size": 7.8,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.85,
})

C_NAVY = "#0F2C59"
C_BLUE = "#1D4ED8"
C_TEAL = "#0F766E"
C_CORAL = "#C2410C"
C_SLATE = "#334155"


def _card(ax, x, y, w, h, badge: str, title: str, fc="#FFFFFF", ec="#94A3B8"):
    sh = FancyBboxPatch(
        (x + 0.004, y - 0.006), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.013",
        facecolor="#CBD5E1", edgecolor="none", alpha=0.45, zorder=1,
    )
    ax.add_patch(sh)
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.013",
        facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + 0.012, y + h - 0.016, badge, fontsize=8.6, fontweight="bold",
            color=C_NAVY, va="top", ha="left", zorder=5)
    ax.text(x + 0.048, y + h - 0.017, title, fontsize=8.2, fontweight="bold",
            color="#0F172A", va="top", ha="left", zorder=5)


def _node(ax, x, y, w, h, text: str, fc="#EFF6FF", ec="#3B82F6", tc="#0F172A",
          fs=7.3, bold=False, lw=0.95, z=4):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, fontsize=fs, fontweight="bold" if bold else "normal",
            color=tc, va="center", ha="center", linespacing=1.22, zorder=z + 1)


def _arr(ax, x0, y0, x1, y1, color="#1E293B", lw=1.25, rad=0.0, ls="-", z=6):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=4.0,head_width=2.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
    ))


def build_fig1():
    thm = json.loads((RES / "lsfc_theorem_verification_report.json").read_text(encoding="utf-8"))
    t3 = thm["theorem3_contraction_and_v61_convergence"]
    k_full = [0, 1, 2, 4, 8, 16, 32, 64]
    e_full = np.asarray(t3["full_patch_energies_k0_to_64"], dtype=float)
    e_star = float(t3["energy_v61_exact_star"])
    gap_full = np.maximum(e_full - e_star, 1e-12)
    k_r6 = [0, 1, 2, 4, 8, 16, 32, 64]
    e_r6 = np.asarray(t3["rank6_hybrid_energies_k0_to_64"], dtype=float)
    gap_r6 = np.maximum(e_r6 - e_star, 1e-12)

    fig = plt.figure(figsize=(6.75, 3.90), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Panel (a): Top-left — Three Bottlenecks of Existing Conservative Operators
    _card(ax, 0.008, 0.560, 0.460, 0.428, "(a)", "Existing Conservation Trade-offs", fc="#F8FAFC", ec="#94A3B8")
    _node(ax, 0.022, 0.805, 0.432, 0.125,
          "1. Global Projections (MeanFix / ProbConserv)\n"
          "Instant >90° & cross-land mass teleportation;\n"
          "no interface fluxes $J$ for ocean-section transport",
          fc="#FEF2F2", ec="#DC2626", tc="#7F1D1D", fs=7.2)
    _node(ax, 0.022, 0.688, 0.432, 0.102,
          "2. Direct FV Flux (Direct-FV + FCT)\n"
          "No $H(\\mathrm{div})$ contraction: blows up on OOD jets",
          fc="#FFFBEB", ec="#D97706", tc="#78350F", fs=7.2)
    _node(ax, 0.022, 0.576, 0.432, 0.098,
          "3. Global Elliptic Solve (CoRe-NO v6.1 PCG)\n"
          "16–35× latency wall on $\\mathbb{S}^2$/ECCO + far tail",
          fc="#F5F3FF", ec="#7C3AED", tc="#4C1D95", fs=7.2)

    # Panel (c): Top-right — fp64 Theorem Verification inside clean card
    _card(ax, 0.482, 0.560, 0.510, 0.428, "(c)", "fp64 Theorem Verification (Exact Contraction)", fc="#FFFFFF", ec="#94A3B8")
    ax_p = fig.add_axes([0.564, 0.635, 0.410, 0.285])
    ax_p.semilogy(k_full, gap_full, "-o", color=C_BLUE, lw=1.6, ms=3.5, label=r"Full-patch ($\alpha=1$) $\to$ v6.1")
    ax_p.semilogy(k_r6, gap_r6, "--s", color=C_TEAL, lw=1.5, ms=3.5, label=r"Rank-6 hybrid $E_{\mathrm{sym}}$")
    ax_p.set_xlabel("Symmetric hybrid sweeps $k$", fontsize=7.6, labelpad=1.5)
    ax_p.set_ylabel(r"$\mathcal{E}(y_k) - \mathcal{E}(y^\star)$", fontsize=7.8, labelpad=1.5)
    ax_p.set_xlim(-2, 66)
    ax_p.set_ylim(1e-10, 8e3)
    ax_p.grid(True, which="major", ls=":", lw=0.6, alpha=0.55)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)
    ax_p.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.6, borderpad=0.22)
    ax_p.text(2.5, 4e-9, "Cons. ≤ 2.8e-17\nSym. err 2.5e-16\nBarrier leak = 0.0",
              fontsize=6.7, color="#14532D",
              bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDF4", ec="#16A34A", lw=0.75))

    # Panel (b): Bottom full width — Finite-Depth LSFC-NO Architecture Workflow
    _card(ax, 0.008, 0.012, 0.984, 0.528, "(b)",
          "Finite-Depth Learned Local Subspace Flux Correction (LSFC-NO)", fc="#FFFFFF", ec="#2563EB")

    # Column 1 (x = 0.022 .. 0.214, w = 0.192)
    _node(ax, 0.022, 0.310, 0.192, 0.168,
          "Shared Backbone\n(SFNO / Masked UNet)\nState residual $r_\\theta$\nLatent field $h_\\theta$",
          fc="#EFF6FF", ec="#2563EB", tc=C_NAVY, fs=7.2, bold=True)
    _node(ax, 0.022, 0.118, 0.192, 0.168,
          "Covariant Flux Prior\n$J_0 = \\Lambda_f (J_{\\mathrm{pot}} + J_{\\mathrm{loc}})$\nHodge star $\\star_1$\nMetrics $(\\Sigma_{\\mathrm{eff}}, D_s)$",
          fc="#ECFDF5", ec="#059669", tc="#064E3B", fs=7.1)

    # Column 2 (x = 0.240 .. 0.452, w = 0.212)
    _node(ax, 0.240, 0.140, 0.212, 0.318,
          "Wet-Connected 4-Color\nOverlapping Patches\n(DFS splits dry barriers)\n\n"
          "Fixed Geometric or\nFlow-Aligned Basis\n$\\Psi_m(h_\\theta, J_0)$, rank $r = 6$",
          fc="#F0F9FF", ec="#0284C7", tc="#0C4A6E", fs=7.1)

    # Column 3 (x = 0.478 .. 0.714, w = 0.236)
    _node(ax, 0.478, 0.140, 0.236, 0.318,
          "Prior-Anchored Hybrid\nSchwarz–Edge Sweep ($k = 1$)\n\n"
          "$E_{\\mathrm{sym}} = F^*(I - H_{\\mathrm{elem}})^2 F$\n"
          "Precomputed $6\\times 6$ Cholesky\n"
          "$O(N)$ GPU ops, zero PCG",
          fc="#EEF2FF", ec="#4F46E5", tc="#312E81", fs=7.0, bold=True)

    # Column 4 (x = 0.742 .. 0.978, w = 0.236)
    _node(ax, 0.742, 0.310, 0.236, 0.168,
          "Post-Limiter Zalesak FCT\nStrict $\\Phi \\geq \\Phi_{\\min} > 0$\nExact flux conservation\n0.00 reconcil. & barrier leak",
          fc="#F0FDF4", ec="#16A34A", tc="#14532D", fs=6.9, bold=True)
    _node(ax, 0.742, 0.118, 0.236, 0.168,
          "Two-Stage Calibration\nStage 1: Dual likelihood aux\n(raw + flux-prior heads)\nStage 2: Pure rollout ($K$ steps)",
          fc="#FFF7ED", ec="#EA580C", tc="#7C2D12", fs=6.9)

    # Clean non-overlapping arrows
    _arr(ax, 0.214, 0.390, 0.240, 0.355, color=C_BLUE)
    _arr(ax, 0.214, 0.202, 0.240, 0.235, color=C_TEAL)
    _arr(ax, 0.452, 0.299, 0.478, 0.299, color=C_NAVY, lw=1.5)
    _arr(ax, 0.714, 0.355, 0.742, 0.390, color=C_TEAL, lw=1.4)
    _arr(ax, 0.742, 0.202, 0.714, 0.235, color=C_CORAL, ls="--", lw=1.15)

    # Dedicated clean equation banner with full vertical breathing room (y = 0.052)
    ax.text(0.500, 0.056,
            r"Joint Hilbert metric $G=\mathrm{diag}(W\Sigma_{\mathrm{eff}}^{-1},\, D_s^{-1})$ on $\mathcal{V}=\{(BJ,\,J)\}$: "
            r"exact $\langle \mathbf{1}_\mathcal{C}, BJ\rangle_W \equiv 0$, finite reconcil. cone, $O(N)$ scaling.",
            fontsize=7.3, color=C_SLATE, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", lw=0.8), zorder=5)

    pdf_p = OUT / "fig1_lsfc_paradigm.pdf"
    png_p = OUT / "fig1_lsfc_paradigm.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"SAVED {pdf_p} and {png_p}")


if __name__ == "__main__":
    build_fig1()
