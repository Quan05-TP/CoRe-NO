"""Figure 3 (6.75 x 2.72 in, 1:1 ICML print scale, ZERO overlap): Benchmark (2) ECCO v4r4 North Atlantic.

Driven 100% programmatically from verified stitched LLC90 grid + held-out 2017 JSONs in `results/ecco_natl_v4r4/`:
  - Panel (a): Stitched LLC90 Tile 10 + Tile 2 North Atlantic bathymetry (88x128), -38W seam,
               preregistered 26.5N RAPID-MOCHA face cut, and Eastern Pacific perturbation zone across Central America.
  - Panel (b): Held-out 2017 closed-loop 26.5N RAPID-MOCHA heat transport RMSE (PW) across 1d/5d/15d/30d.
  - Panel (c): Held-out 2017 full-depth heat-content RMSE (30d, GJ/m^2) + Pac->Atl continental barrier leak & latency.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DECCO = ROOT / "results" / "ecco_natl_v4r4"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 5.4,
    "axes.linewidth": 0.85,
})

STYLES = {
    "lsfc_learned":  {"label": "LSFC-Learn (ours)", "color": "#1D4ED8", "marker": "o", "ls": "-",  "lw": 1.8},
    "lsfc_fixed":    {"label": "LSFC-Fixed (ours)", "color": "#0F766E", "marker": "s", "ls": "-",  "lw": 1.6},
    "v61_hdiv_fp64": {"label": "v6.1 H(div) fp64",  "color": "#7C3AED", "marker": "D", "ls": "--", "lw": 1.4},
    "direct_fv_fct": {"label": "Direct-FV",         "color": "#D97706", "marker": "^", "ls": ":",  "lw": 1.3},
    "mean_fix":      {"label": "MeanFix",           "color": "#DC2626", "marker": "v", "ls": "-.", "lw": 1.2},
    "probconserv":   {"label": "ProbConserv",       "color": "#9333EA", "marker": "P", "ls": "-.", "lw": 1.2},
    "unconstrained": {"label": "UNet (Unconstr.)",  "color": "#64748B", "marker": "x", "ls": "--", "lw": 1.2},
}


def load_recs(mode: str):
    if mode == "v61_hdiv_fp64":
        p = DECCO / "res_ecco_v61_hdiv_fp64_s42.json"
        return [json.loads(p.read_text(encoding="utf-8"))] if p.exists() else []
    recs = []
    for s in (42, 43, 44):
        p = DECCO / f"res_ecco_{mode}_s{s}.json"
        if p.exists():
            recs.append(json.loads(p.read_text(encoding="utf-8")))
    return recs


def build_fig3():
    grid_npz = np.load(str(DECCO / "ecco_grid_meta.npz"))
    Depth = grid_npz["Depth"]       # [88, 128]
    wet = grid_npz["wet"].astype(bool)
    atl = grid_npz["atl_mask"].astype(bool)
    YC = grid_npz["YC"]
    XC = grid_npz["XC"]
    pac = wet & (~atl) & (XC < -85.0)

    base = json.loads((DECCO / "ecco_baselines_2017.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.68), dpi=300,
                             gridspec_kw={"width_ratios": [1.18, 1.06, 1.06], "wspace": 0.36})

    # ------------------------------------------------------------------
    # Panel (a): Stitched LLC90 Tile 10 + Tile 2 North Atlantic Bathymetry
    # ------------------------------------------------------------------
    ax = axes[0]
    depth_km = np.where(wet, Depth / 1000.0, np.nan)
    cmap = plt.cm.GnBu.copy()
    cmap.set_bad(color="#E2E8F0")
    im = ax.imshow(depth_km, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=5.5)

    # Highlight Eastern Pacific perturbation basin (red hatch/overlay)
    pac_rgba = np.zeros((*wet.shape, 4), dtype=np.float32)
    pac_rgba[pac] = [0.86, 0.15, 0.15, 0.50]
    ax.imshow(pac_rgba, origin="lower", aspect="auto")

    # Draw -38W Tile 10 / Tile 2 seam (local col = 89 - 12 = 77.5)
    ax.axvline(77.5, color="#F59E0B", ls="--", lw=1.1, label="Tile10/2 seam (-38°W)")

    # Draw exact 26.5N RAPID-MOCHA coast-to-coast contour inside Atlantic!
    ax.contour(np.where(atl, YC, np.nan), levels=[26.5], colors=["#DC2626"], linewidths=1.8)
    ax.text(56, 20, "26.5°N RAPID", color="#991B1B", fontsize=5.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#DC2626", lw=0.6))
    ax.text(10, 10, "E. Pac.\n(+1 GJ)", color="#7F1D1D", fontsize=5.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="#DC2626", lw=0.5, alpha=0.88))
    ax.text(80, 74, "-38°W\nseam", color="#92400E", fontsize=5.3, fontweight="bold")

    # Lon/Lat ticks from native XC/YC
    xt = [10, 45, 78, 112]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{XC[44, c]:.0f}°" for c in xt], fontsize=6.4)
    yt = [8, 30, 56, 80]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{YC[r, 64]:.0f}°N" for r in yt], fontsize=6.4)
    ax.set_xlabel("Longitude (stitched LLC90)")
    ax.set_ylabel("Latitude")
    ax.set_title("(a) Stitched ECCO v4r4 Grid", fontweight="bold", fontsize=8.0, pad=5)
    cb = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.02)
    cb.ax.tick_params(labelsize=5.6)
    cb.set_label("Depth (km)", fontsize=6.0)

    # ------------------------------------------------------------------
    # Panel (b): 26.5N RAPID-MOCHA Transport RMSE (PW) across 1d..30d
    # ------------------------------------------------------------------
    ax = axes[1]
    leads = ["1d", "5d", "15d", "30d"]
    xp = np.arange(len(leads))
    for mode in ("unconstrained", "mean_fix", "probconserv", "direct_fv_fct", "v61_hdiv_fp64", "lsfc_fixed", "lsfc_learned"):
        recs = load_recs(mode)
        if not recs:
            continue
        m_vals = [np.mean([r["eval_test_2017"]["horizons"][h]["Q265_flux"]["rmse_PW"] for r in recs]) for h in leads]
        s_vals = [np.std([r["eval_test_2017"]["horizons"][h]["Q265_flux"]["rmse_PW"] for r in recs]) for h in leads]
        st = STYLES[mode]
        ax.errorbar(xp, m_vals, yerr=s_vals if len(recs) > 1 else None,
                    color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"],
                    ms=3.6, capsize=1.8, elinewidth=0.85, label=st["label"])

    clim_q = [base["climatology"]["horizons"][h]["Q265_flux"]["rmse_PW"] for h in leads]
    ax.plot(xp, clim_q, color="#0F172A", marker="|", ls=":", lw=1.1, ms=5, label="Seasonal Clim.")
    ax.set_xticks(xp)
    ax.set_xticklabels(leads)
    ax.set_xlabel("Closed-loop lead time (2017)")
    ax.set_ylabel("26.5°N $Q$ RMSE (PW)")
    ax.set_title("(b) 26.5°N RAPID Transport", fontweight="bold", fontsize=8.0, pad=5)
    ax.grid(True, ls=":", lw=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=True, framealpha=0.94, ncol=2, fontsize=4.9,
              borderpad=0.2, handlelength=1.15, columnspacing=0.5, labelspacing=0.2)

    # ------------------------------------------------------------------
    # Panel (c): Held-Out 2017 30d Heat Content RMSE + Continental Leak
    # ------------------------------------------------------------------
    ax = axes[2]
    show = ["unconstrained", "mean_fix", "probconserv", "direct_fv_fct", "v61_hdiv_fp64", "lsfc_fixed", "lsfc_learned"]
    short = ["UNet", "Mean\nFix", "Prob\nCons", "Dir\nFV", "v6.1\nfp64", "LSFC\nFixed", "LSFC\nLearn"]
    h30_m, h30_s, leaks, colors = [], [], [], []
    for mk in show:
        recs = load_recs(mk)
        if not recs:
            h30_m.append(0.0); h30_s.append(0.0); leaks.append(0.0)
        else:
            vals = [r["eval_test_2017"]["horizons"]["30d"]["H_rmse_GJ_m2"] for r in recs]
            h30_m.append(float(np.mean(vals)))
            h30_s.append(float(np.std(vals)) if len(recs) > 1 else 0.0)
            leaks.append(float(np.mean([r["eval_test_2017"]["continental_barrier_test"]["atlantic_leak_max_GJ_m2"] for r in recs])))
        colors.append(STYLES[mk]["color"])

    xi = np.arange(len(show))
    ax.bar(xi, h30_m, 0.62, yerr=h30_s, color=colors, edgecolor="#0F172A", lw=0.55, capsize=1.8, error_kw={"lw": 0.8})
    z_h30 = base["zero_transport"]["horizons"]["30d"]["H_rmse_GJ_m2"]
    ax.axhline(z_h30, color="#0F172A", ls="--", lw=0.9, label=f"Pure Forcing ({z_h30:.2f})")

    ymax = max(max(h30_m) + max(h30_s), z_h30) * 1.28
    for i, lv in enumerate(leaks):
        top = h30_m[i] + h30_s[i] + ymax * 0.025
        if lv > 1e-6:
            ax.text(i, top, f"{lv:.2f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#B91C1C")
        elif show[i].startswith("lsfc"):
            ax.text(i, top, "0.00", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#15803D")

    ax.set_xticks(xi)
    ax.set_xticklabels(short, fontsize=6.0)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("30d $H$ RMSE (GJ/m²)")
    ax.set_title("(c) 30d Heat Skill & Pac→Atl Leak", fontweight="bold", fontsize=8.0, pad=5)
    ax.grid(True, axis="y", ls=":", lw=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=5.4, borderpad=0.2)

    fig.subplots_adjust(left=0.068, right=0.99, bottom=0.18, top=0.89)
    pdf_p = OUT / "fig3_ecco_natl_rapid.pdf"
    png_p = OUT / "fig3_ecco_natl_rapid.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"SAVED {pdf_p} and {png_p}")


if __name__ == "__main__":
    build_fig3()
