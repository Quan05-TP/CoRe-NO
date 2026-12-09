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
    pac = wet & (~atl) & (XC < -85.0) & (YC < 35.0)

    base = json.loads((DECCO / "ecco_baselines_2017.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.70), dpi=300,
                             gridspec_kw={"width_ratios": [1.18, 1.04, 1.06], "wspace": 0.42})

    # ------------------------------------------------------------------
    # Panel (a): Stitched LLC90 Tile 10 + Tile 2 North Atlantic Bathymetry
    # ------------------------------------------------------------------
    ax = axes[0]
    depth_km = np.where(wet, Depth / 1000.0, np.nan)
    cmap = plt.cm.GnBu.copy()
    cmap.set_bad(color="#E2E8F0")
    im = ax.imshow(depth_km, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=5.5)

    # Highlight Eastern Pacific perturbation basin (red) and Tropical Atlantic (<22N, orange) + Subpolar (>52N, purple outline)
    pac_rgba = np.zeros((*wet.shape, 4), dtype=np.float32)
    pac_rgba[pac] = [0.86, 0.15, 0.15, 0.52]
    ax.imshow(pac_rgba, origin="lower", aspect="auto")

    # Draw -38W Tile 10 / Tile 2 seam (local col = 89 - 12 = 77.5)
    ax.axvline(77.5, color="#F59E0B", ls="--", lw=1.1)

    # Draw exact 26.5N RAPID-MOCHA coast-to-coast contour inside Atlantic!
    ax.contour(np.where(atl, YC, np.nan), levels=[26.5], colors=["#DC2626"], linewidths=1.8)
    ax.contour(np.where(atl, YC, np.nan), levels=[52.0], colors=["#7C3AED"], linewidths=1.1, linestyles=":")
    ax.text(47, 17, "26.5°N cut", color="#991B1B", fontsize=5.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#DC2626", lw=0.6))
    ax.text(3, 5, "E. Pac.", color="#7F1D1D", fontsize=5.7, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="#DC2626", lw=0.5, alpha=0.9))
    ax.text(80, 74, "-38°W\nseam", color="#92400E", fontsize=5.7, fontweight="bold")
    ax.text(26, 66, ">52°N\nSubpolar", color="#5B21B6", fontsize=5.7, fontweight="bold")

    # Lon/Lat ticks from native XC/YC
    xt = [10, 45, 78, 112]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{XC[44, c]:.0f}°" for c in xt], fontsize=6.2)
    yt = [8, 30, 56, 80]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{YC[r, 64]:.0f}°N" for r in yt], fontsize=6.2)
    ax.set_xlabel("Longitude (stitched LLC90)")
    ax.set_ylabel("Latitude")
    ax.set_title("(a) Stitched ECCO v4r4 Grid", fontweight="bold", fontsize=8.0, pad=5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cb.ax.tick_params(labelsize=5.5)
    cb.ax.set_title("km", fontsize=5.8, pad=3)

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
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Closed-loop lead time (2017)")
    ax.set_ylabel("26.5°N $Q$ RMSE (PW)")
    ax.set_title("(b) 26.5°N Model Transport", fontweight="bold", fontsize=8.0, pad=5)
    ax.grid(True, ls=":", lw=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2, fontsize=5.5,
              borderpad=0.18, handlelength=1.0, handletextpad=0.25, columnspacing=0.40, labelspacing=0.18)

    # ------------------------------------------------------------------
    # Panel (c): 30d Q26.5 RMSE + Real-Earth Teleportation (Pac->Atl & >3300km Subpolar)
    # ------------------------------------------------------------------
    ax = axes[2]
    show = ["unconstrained", "mean_fix", "probconserv", "direct_fv_fct", "v61_hdiv_fp64", "lsfc_fixed", "lsfc_learned"]
    short = ["UNet", "Mean\nFix", "Prob\nCons", "Dir\nFV", "v6.1\nfp64", "LSFC\nFixed", "LSFC\nLearn"]
    q30_m, q30_s, subp_l, pac_l, r30_m = [], [], [], [], []
    present = []
    for mk, sn in zip(show, short):
        recs = load_recs(mk)
        if not recs:
            continue
        present.append((mk, sn))
        qvals = [r["eval_test_2017"]["horizons"]["30d"]["Q265_flux"]["rmse_PW"] for r in recs]
        rvals = [r["eval_test_2017"]["horizons"]["30d"]["Q265_flux"]["corr"] for r in recs]
        q30_m.append(float(np.mean(qvals)))
        q30_s.append(float(np.std(qvals)) if len(recs) > 1 else 0.0)
        r30_m.append(float(np.mean([rv for rv in rvals if rv is not None])))
        pac_l.append(float(np.mean([r["eval_test_2017"]["continental_barrier_test"]["atlantic_leak_max_GJ_m2"] for r in recs])))
        subp_l.append(float(np.mean([r["eval_test_2017"]["continental_barrier_test"]["intra_atl_trop_to_subpolar_max_GJ_m2"] for r in recs])))

    xi = np.arange(len(present))
    w = 0.37
    ax.bar(xi - w / 2, q30_m, w, yerr=q30_s, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.55,
           capsize=1.7, error_kw={"lw": 0.75}, label="30d $Q_{26.5}$ RMSE (PW)")
    ax.bar(xi + w / 2, subp_l, w, color="#EF4444", edgecolor="#991B1B", lw=0.55,
           label=">3300km Subp. Leak (GJ/m²)")

    ymax = max(max(q30_m) + max(q30_s), max(subp_l)) * 1.48
    for i, (mk, _) in enumerate(present):
        top = max(q30_m[i] + q30_s[i], subp_l[i]) + ymax * 0.030
        if subp_l[i] == 0.0 and pac_l[i] == 0.0 and mk == "lsfc_fixed":
            ax.text(i - 0.12, top + ymax * 0.01, f"0.00\nr={r30_m[i]:.2f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#15803D")
        elif subp_l[i] == 0.0 and pac_l[i] == 0.0 and mk == "lsfc_learned":
            ax.text(i + 0.14, top + ymax * 0.14, f"0.00\nr={r30_m[i]:.2f}", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#15803D")
        elif pac_l[i] > 1e-4:
            ax.text(i + 0.04, top, f"Pac:{pac_l[i]:.3f}\nr={r30_m[i]:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#B91C1C")
        elif subp_l[i] > 1e-4:
            # Show BOTH subpolar leak and correlation r (stagger v6.1 neatly to avoid horizontal touching!)
            dy_e = ymax * 0.02 if subp_l[i] > 0.5 else ymax * 0.16
            ax.text(i, top + dy_e, f"{subp_l[i]:.2f}\nr={r30_m[i]:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#B91C1C")
        else:
            dx = 0.08 if mk == "unconstrained" else 0.08
            dy_u = ymax * 0.08 if mk == "unconstrained" else ymax * 0.04
            ax.text(i + dx, top + dy_u, f"r={r30_m[i]:.2f}", ha="center", va="bottom", fontsize=5.7, color="#475569")

    ax.set_xticks(xi)
    ax.set_xticklabels([sn for _, sn in present], fontsize=6.1)
    ax.set_xlim(-0.72, len(present) - 0.30)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Error (PW) / Leak (GJ/m²)")
    ax.set_title("(c) 30d $Q_{26.5}$ & Reconcil. Locality", fontweight="bold", fontsize=8.0, pad=5)
    ax.grid(True, axis="y", ls=":", lw=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.7, borderpad=0.2)

    fig.subplots_adjust(left=0.068, right=0.99, bottom=0.18, top=0.89)
    pdf_p = OUT / "fig3_ecco_natl_rapid.pdf"
    png_p = OUT / "fig3_ecco_natl_rapid.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"SAVED {pdf_p} and {png_p}")


if __name__ == "__main__":
    build_fig3()
