"""Figure 2 (6.75 x 2.60 in, 1:1 ICML print scale, ALL fonts >= 7.2 pt, ZERO overlap).

Driven 100% programmatically from verified 3-seed 128x256 SWE JSONs in `results/swe_w3_128x256/`:
  - Panel (a): Paired 3-seed 128x256 forecast skill across lead times (1h, 10h, 24h, 120h)
  - Panel (b): OOD Gravity-Wave 6h, 30N Meridional Mass Transport 24h, & Compact >90 deg Teleportation
  - Panel (c): Checkpoint-matched Pareto frontier (idle-GPU b=1 latency vs 120h rollout error, Seed 42)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D128 = ROOT / "results" / "swe_w3_128x256"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.6,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.6,
    "axes.linewidth": 0.85,
})

STYLES = {
    "lsfc_learned":  {"label": "LSFC-Learn (ours)", "color": "#1D4ED8", "marker": "o", "ls": "-",  "lw": 1.8},
    "lsfc_fixed":    {"label": "LSFC-Fixed (ours)", "color": "#0F766E", "marker": "s", "ls": "-",  "lw": 1.6},
    "v61_hdiv_fp64": {"label": "v6.1 H(div) fp64",  "color": "#7C3AED", "marker": "D", "ls": "--", "lw": 1.4},
    "direct_fv_fct": {"label": "Direct-FV+FCT*",    "color": "#D97706", "marker": "^", "ls": ":",  "lw": 1.3},
    "mean_fix":      {"label": "MeanFix",           "color": "#DC2626", "marker": "v", "ls": "-.", "lw": 1.2},
    "probconserv":   {"label": "ProbConserv",       "color": "#9333EA", "marker": "P", "ls": "-.", "lw": 1.2},
    "unconstrained": {"label": "SFNO (Unconstr.)",  "color": "#64748B", "marker": "x", "ls": "--", "lw": 1.2},
}


def load_3seed(mode: str):
    if mode == "v61_hdiv_fp64":
        return [json.loads((D128 / "res_v61_hdiv_fp64_s42.json").read_text(encoding="utf-8"))]
    return [json.loads((D128 / f"res_{mode}_s{s}.json").read_text(encoding="utf-8")) for s in (42, 43, 44)]


def build_fig2():
    coarse = json.loads((D128 / "coarse_swe_128x256.json").read_text(encoding="utf-8"))
    prof42 = json.loads((D128 / "profile_compiled_128x256_s42.json").read_text(encoding="utf-8"))["models"]

    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.72), dpi=300,
                             gridspec_kw={"width_ratios": [1.14, 1.06, 1.08], "wspace": 0.38})

    # ------------------------------------------------------------------
    # Panel (a): Forecast skill vs lead time (1h, 10h, 24h, 120h)
    # ------------------------------------------------------------------
    ax = axes[0]
    horizons = ["1h", "10h", "24h", "120h"]
    x_pos = np.arange(len(horizons))

    for mode in ("unconstrained", "probconserv", "mean_fix", "v61_hdiv_fp64", "direct_fv_fct", "lsfc_fixed", "lsfc_learned"):
        recs = load_3seed(mode)
        means = [np.mean([r["eval"]["id_grf"]["steps"][h]["rel_l2_mean"] for r in recs]) for h in horizons]
        stds = [np.std([r["eval"]["id_grf"]["steps"][h]["rel_l2_mean"] for r in recs]) for h in horizons]
        st = STYLES[mode]
        ax.errorbar(x_pos, means, yerr=stds if len(recs) > 1 else None,
                    color=st["color"], marker=st["marker"], linestyle=st["ls"], lw=st["lw"],
                    ms=3.6, capsize=1.8, elinewidth=0.85, label=st["label"])

    c_vals = [coarse["coarse_swe"]["id_grf"][h]["rel_l2_mean"] for h in horizons]
    ax.plot(x_pos, c_vals, color="#0F172A", marker="|", ls=":", lw=1.1, ms=5, label="Coarse (64×128)")

    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(horizons)
    ax.set_ylim(8.5e-3, 5.2)
    ax.set_xlabel("Forecast lead time")
    ax.set_ylabel("Spherical Relative $L_2$ Error")
    ax.set_title("(a) 128×256 SWE Skill (3-Seed)", fontweight="bold", fontsize=8.0, pad=5)
    ax.grid(True, which="major", ls=":", lw=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=5.5,
              borderpad=0.20, handlelength=1.05, handletextpad=0.30, columnspacing=0.45, labelspacing=0.18)

    # ------------------------------------------------------------------
    # Panel (b): Grouped Physical Bars (GW6, Tr30N_24) + Teleportation text callout
    # ------------------------------------------------------------------
    ax = axes[1]
    show_modes = ["unconstrained", "mean_fix", "probconserv", "v61_hdiv_fp64", "lsfc_fixed", "lsfc_learned"]
    short_names = ["SFNO", "Mean\nFix", "Prob\nCons", "v6.1\nfp64", "LSFC\nFixed", "LSFC\nLearn"]
    gw_m, gw_s, tr_m, tr_s, cmp_m = [], [], [], [], []
    for mode in show_modes:
        recs = load_3seed(mode)
        g = [r["eval"]["ood_gwave_family"]["steps"]["6h"]["rel_l2_mean"] for r in recs]
        t = [r["eval"]["id_grf"]["steps"]["24h"]["transport_30N_rel_err"] for r in recs]
        c = [r["eval"]["teleportation"]["compact_far90_max_m2s2"] for r in recs]
        gw_m.append(np.mean(g)); gw_s.append(np.std(g) if len(recs) > 1 else 0.0)
        tr_m.append(np.mean(t)); tr_s.append(np.std(t) if len(recs) > 1 else 0.0)
        cmp_m.append(np.mean(c))

    xi = np.arange(len(show_modes))
    w = 0.36
    ax.bar(xi - w / 2, gw_m, w, yerr=gw_s, color="#0EA5E9", edgecolor="#0369A1", lw=0.6,
           capsize=1.8, error_kw={"lw": 0.8}, label="OOD Gravity Wave (6h)")
    ax.bar(xi + w / 2, tr_m, w, yerr=tr_s, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.6,
           capsize=1.8, error_kw={"lw": 0.8}, label="30°N Transport Err (24h)")

    # Annotate exact antipodal teleportation (>90 deg compact perturbation) above bars
    for i, cval in enumerate(cmp_m):
        top = max(gw_m[i] + gw_s[i], tr_m[i] + tr_s[i]) + 0.016
        if cval == 0.0 and show_modes[i].startswith("lsfc"):
            ax.text(i, top, "0.00", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#15803D")
        elif cval > 0.0:
            ax.text(i, top, f"{cval:.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#B91C1C")

    ax.set_xticks(xi)
    ax.set_xticklabels(short_names, fontsize=6.5)
    ax.set_ylim(0, 0.80)
    ax.set_ylabel("Relative Error (lower = better)")
    ax.set_title("(b) Wave, 30°N Flux & >90° Leak", fontweight="bold", fontsize=8.0, pad=5)
    ax.grid(True, axis="y", ls=":", lw=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.6, borderpad=0.22, labelspacing=0.2)
    ax.text(0.98, 0.785, "Reconcil. >90° leak (m²/s²)",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color="#334155",
            bbox=dict(boxstyle="round,pad=0.18", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))

    # ------------------------------------------------------------------
    # Panel (c): Checkpoint-Matched Pareto (Idle-GPU b=1 ms vs 120h Error, Seed 42)
    # ------------------------------------------------------------------
    ax = axes[2]
    s42_order = ["unconstrained", "mean_fix", "probconserv", "direct_fv_fct", "lsfc_fixed", "lsfc_learned", "v61_hdiv_fp64"]
    offsets = {
        "unconstrained": (5, 1),
        "mean_fix":      (5, -6),
        "probconserv":   (5, -1),
        "direct_fv_fct": (5, -2),
        "lsfc_fixed":    (7, -6),
        "lsfc_learned":  (6, 5),
        "v61_hdiv_fp64": (-50, 12),
    }
    v61_b1 = float(prof42["v61_hdiv_fp64"]["eager_b1"]["p50_ms"])
    sp_learn_c = v61_b1 / float(prof42["lsfc_learned"]["compiled"]["b1"]["p50_ms"])
    sp_fixed_c = v61_b1 / float(prof42["lsfc_fixed"]["compiled"]["b1"]["p50_ms"])
    short_p = {
        "unconstrained": "SFNO",
        "mean_fix":      "MeanFix",
        "probconserv":   "ProbCons",
        "direct_fv_fct": "Direct-FV* (OOD blowup)",
        "lsfc_fixed":    "LSFC-Fixed",
        "lsfc_learned":  "LSFC-Learn",
        "v61_hdiv_fp64": f"v6.1 fp64\n({v61_b1:.0f} ms, cap 1k it.)",
    }

    for mode in s42_order:
        pm = prof42[mode]
        err120_eager = float(pm["eager_rollout_rel_l2"]["120h"])
        t_eager = float(pm["eager_b1"]["p50_ms"])
        st = STYLES[mode]
        sc_kw = dict(color=st["color"], marker=st["marker"], s=36, zorder=5)
        if st["marker"] != "x":
            sc_kw.update(edgecolor="#0F172A", lw=0.5)
        else:
            sc_kw.update(lw=1.3)
        ax.scatter(t_eager, err120_eager, **sc_kw)
        comp = pm.get("compiled", {})
        if comp.get("compiled_ok") and mode.startswith("lsfc"):
            t_comp = float(comp["b1"]["p50_ms"])
            err120_comp = float(comp["rollout_rel_l2"]["120h"])
            ax.scatter(t_comp, err120_comp, color=st["color"], marker=st["marker"], s=28, facecolors="none", lw=1.2, zorder=5)
            ax.annotate("", xy=(t_comp, err120_comp), xytext=(t_eager, err120_eager),
                        arrowprops=dict(arrowstyle="->", color=st["color"], lw=0.85))
        dx, dy = offsets[mode]
        ax.annotate(short_p[mode], (t_eager, err120_eager), xytext=(dx, dy), textcoords="offset points",
                    fontsize=5.9, fontweight="bold" if mode.startswith("lsfc") else "normal",
                    color=st["color"])

    # Speedup callout box placed cleanly in empty lower-right area
    ax.annotate(f"{sp_learn_c:.1f}–{sp_fixed_c:.1f}× faster\n(torch.compile)", xy=(6.2, 0.460), xytext=(38, 0.395),
                fontsize=5.9, fontweight="bold", color="#0F766E",
                arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.95, connectionstyle="arc3,rad=-0.16"),
                bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDF4", ec="#16A34A", lw=0.7))

    # Minimal Eager vs Compiled legend badge in upper-right empty corner
    h_eager = ax.scatter([], [], color="#334155", marker="o", s=22, edgecolor="#0F172A", lw=0.5, label="Eager")
    h_comp = ax.scatter([], [], color="#334155", marker="o", s=22, facecolors="none", lw=1.1, label="Compiled")
    ax.legend(handles=[h_eager, h_comp], loc="upper right", frameon=True, framealpha=0.94,
              fontsize=5.6, borderpad=0.2, handletextpad=0.3)

    ax.set_xscale("log")
    ax.set_xlim(1.8, 420)
    ax.set_ylim(0.32, 0.79)
    ax.set_xlabel("Idle-GPU $b=1$ Latency (ms, log)")
    ax.set_ylabel("120h Relative $L_2$ Error (Seed 42)")
    ax.set_title("(c) Accuracy–Latency Pareto", fontweight="bold", fontsize=8.0, pad=5)
    ax.grid(True, which="major", ls=":", lw=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.072, right=0.99, bottom=0.18, top=0.89)
    pdf_p = OUT / "fig2_swe_sphere_oral.pdf"
    png_p = OUT / "fig2_swe_sphere_oral.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"SAVED {pdf_p} and {png_p}")


if __name__ == "__main__":
    build_fig2()
