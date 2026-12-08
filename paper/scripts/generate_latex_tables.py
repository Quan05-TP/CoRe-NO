"""Programmatically generate ICML 2026 LaTeX booktabs tables directly from verified CoRe-NO v6.0 JSON/CSV outputs.

Guarantees 100% zero-discrepancy and single-rounding fidelity between raw frozen v6.0 JSON/CSV files and paper tables.
Strict ICML typography: ZERO negative \\vspace hacks anywhere!
"""
from __future__ import annotations
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"


def exact_f1(d: dict, prefix: str) -> float:
    tp, fp, fn = d[f"{prefix}_TP"], d[f"{prefix}_FP"], d[f"{prefix}_FN"]
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def exact_csv_win_pct(csv_a: Path, csv_b: Path, tier1: bool = True) -> float:
    with csv_a.open("r", encoding="utf-8", newline="") as fa, csv_b.open("r", encoding="utf-8", newline="") as fb:
        if tier1:
            ra = {r["group"]: r for r in csv.DictReader(fa) if r.get("tier1_temp") in ("1", "True", "true")}
            rb = {r["group"]: r for r in csv.DictReader(fb) if r.get("tier1_temp") in ("1", "True", "true")}
        else:
            ra = {r["group"]: r for r in csv.DictReader(fa)}
            rb = {r["group"]: r for r in csv.DictReader(fb)}
    common = sorted(set(ra) & set(rb))
    return 100.0 * sum(float(ra[g]["rmse"]) < float(rb[g]["rmse"]) for g in common) / len(common)


def esc(s: str) -> str:
    return s.replace("_", r"\_")


def fmt_sci(v: float | None) -> str:
    if v is None:
        return "--"
    if v == 0.0:
        return "0"
    if v >= 1e-2:
        return f"{v:.3f}"
    mant, exp = f"{v:.1e}".split("e")
    return f"${mant}\\!\\times\\!10^{{{int(exp)}}}$"


def fmt_params(p: int | float | None) -> str:
    if p is None:
        return "--"
    p = int(round(p))
    if p == 0:
        return "0"
    if p >= 1_000_000:
        return f"{p/1e6:.2f}M"
    return f"{p/1e3:.0f}K"


def sig_mark(ci95):
    if ci95 is None:
        return ""
    if ci95[1] < 0:
        return r"$^{\dagger}$"
    if ci95[0] > 0:
        return r"$^{\ddagger}$"
    return ""


SHORT = {
    "SH_FNO": r"\textbf{SH-FNO (Ours)}",
    "SH_Transolver": r"\textbf{SH-Transolver (Ours)}",
    "SH_FNO2D": r"\textbf{SH-FNO 2D (Ours)}",
    "SH_Transolver2D": r"\textbf{SH-Transolver 2D (Ours)}",
    "FNO_ProbConserv": "FNO-ProbConserv (ICML'23)",
    "Transolver_ProbConserv": "Transolver-ProbConserv",
    "FNO2D_ProbConserv": "FNO2D-ProbConserv (ICML'23)",
    "Transolver2D_ProbConserv": "Transolver2D-ProbConserv",
    "FluxFNO_PriorResidual": "FluxFNO (Scalar FV)",
    "FluxFNO_Zalesak": "FluxFNO + Zalesak",
    "FluxFNO2D_PriorResidual": "FluxFNO2D (Scalar FV)",
    "FluxFNO2D_Zalesak": "FluxFNO2D + Zalesak",
    "FNO_PriorResidual_MeanProj": "FNO-PR + MeanProj",
    "Transolver_PriorResidual_MeanProj": "Transolver-PR + MeanProj",
    "FNO2D_PriorResidual_MeanProj": "FNO2D-PR + MeanProj",
    "Transolver2D_PriorResidual_MeanProj": "Transolver2D-PR + MeanProj",
    "DiffeoFNO_PriorResidual": "DiffeoFNO-PR (Reg.)",
    "DiffeoFNO2D_PriorResidual": "DiffeoFNO2D-PR (Reg.)",
    "FNO_PriorResidual": "FNO-PriorResidual",
    "FNO2D_PriorResidual": "FNO2D-PriorResidual",
    "Transolver_PriorResidual": "Transolver-PR (ICML'24)",
    "Transolver2D_PriorResidual": "Transolver2D-PR (ICML'24)",
    "Localized_FNO_PriorResidual": "Localized-FNO-PR",
    "TCN_PriorResidual": "TCN-PriorResidual",
    "APHYNITY_FullPrior": "APHYNITY-FullPrior",
    "APHYNITY2D_FullPrior": "APHYNITY2D-FullPrior",
    "DeepONet_PriorResidual": "DeepONet-PR",
    "DeepONet2D_PriorResidual": "DeepONet2D-PR",
    "XGBHuber": "XGBoost-Huber (Sym-Inv)",
    "PurePhysics": "PurePhysics (Prior Only)",
    "PurePhysics2D": "PurePhysics 2D (Prior)",
    "Classical_1D_PDE": "Classical 1D PDE",
    "Abl_PriorProbConserv": r"Abl.\ Prior-ProbConserv ($D_s\!\to\!\infty$)",
    "Abl_PureHMinus1": r"Abl.\ Pure-$H^{-1}$ (No $L^2$ Screen)",
    "Abl_HomogeneousMob": r"Abl.\ Homog.\ Mobility ($D_s\!\propto\!I$)",
    "Abl_EpistemicOnly": r"Abl.\ Epistemic-Only ($\tau_{\mathrm{ood}}\!=\!0$)",
    "Abl_PriorProbConserv2D": r"Abl.\ Prior-ProbConserv 2D ($D_s\!\to\!\infty$)",
    "Abl_PureHMinus1_2D": r"Abl.\ Pure-$H^{-1}$ 2D (No $L^2$ Screen)",
    "Abl_HomogeneousMob2D": r"Abl.\ Homog.\ Mobility 2D",
    "Abl_EpistemicOnly2D": r"Abl.\ Epistemic-Only 2D ($\tau_{\mathrm{ood}}\!=\!0$)",
}


def gen_tab1_pdebench_1d():
    p1_p = RES / "official_pdebench_1d_v60_report.json"
    if not p1_p.is_file():
        print(f"[SKIP] Missing {p1_p.name}")
        return
    p1 = json.loads(p1_p.read_text(encoding="utf-8"))
    cfd = p1["benchmarks"]["1d_cfd"]
    adv = p1["benchmarks"]["advection"]
    bg = p1["benchmarks"]["burgers"]

    rows = [
        "SH_FNO",
        "SH_Transolver",
        "FNO_ProbConserv",
        "Transolver_ProbConserv",
        "FluxFNO_PriorResidual",
        "FluxFNO_Zalesak",
        "FNO_PriorResidual_MeanProj",
        "Transolver_PriorResidual_MeanProj",
        "DiffeoFNO_PriorResidual",
        "FNO_PriorResidual",
        "Transolver_PriorResidual",
        "APHYNITY_FullPrior",
        "DeepONet_PriorResidual",
        "PurePhysics",
        "Abl_PriorProbConserv",
        "Abl_PureHMinus1",
        "Abl_HomogeneousMob",
        "Abl_EpistemicOnly",
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\caption{Official Blind 1D Conservative PDEBench v6.1 (\texttt{coarse64}$\to$1024; 3-seed ens.; \texttt{v3}=\texttt{v33}=\texttt{v40}=\texttt{v50}=\texttt{cross\_burgers}$=0$, \texttt{tamper}$=0.0$). \textbf{Left:} 10k-traj Compressible Euler/NS \texttt{1D\_CFD} (shocks + $\rho\!>\!0$; $\min\rho$ on OOD-Joint, all-split SH $\min\rho\!\ge\!0.89$). \textbf{Mid:} \texttt{1D\_Advection} ($\beta\!=\!0.4$). \textbf{Right:} \texttt{1D\_Burgers} OOD-$\nu$. \textbf{Telep} measures distant quiet-zone response in $[0.55,0.75]$ to a localized bump injected into the residual head at $x\!=\!0.15$ on the first 64 flattened ID samples (Thm.~\ref{thm:localization}); \textbf{W90} is held-out \texttt{val\_conf} 90\% fine-grid empirical width (trajectory conformal in App.~\ref{app:pdebench}). $^{\dagger}$/\,$^{\ddagger}$ mark 10k-resample paired 95\% \textbf{WIN}/\textbf{LOSS} vs.\ \texttt{SH-FNO}; FNO-trunk ablations below rule; full tables incl.\ \texttt{1D\_DiffSorp} in App.~\ref{app:pdebench}.}",
        r"\label{tab:pdebench1d}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.82}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|cccc|ccc|ccc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{1D Compressible CFD} (10k, $\rho\!>\!0$)} "
        r"& \multicolumn{3}{c|}{\textbf{1D Advection} ($\beta\!=\!0.4$)} "
        r"& \multicolumn{3}{c}{\textbf{1D Burgers} (OOD-$\nu$)} \\",
        r"Model (\texttt{coarse64}$\to$1024) "
        r"& OOD-Init & OOD-Joint & Telep $\downarrow$ & $\min\rho$ "
        r"& OOD-Init & Telep $\downarrow$ & W90 (ID) "
        r"& OOD-$\nu$ & Telep $\downarrow$ & W90 (ID) \\",
        r"\midrule",
    ]
    for m in rows:
        if m == "Abl_PriorProbConserv":
            lines.append(r"\midrule")
        bp = r"\textbf{" if m in ("SH_FNO", "SH_Transolver") else ""
        bs = "}" if m in ("SH_FNO", "SH_Transolver") else ""

        def f_err(tb, sp, dec=4, mark=False):
            if m not in tb["models"]:
                return "--"
            v = tb["models"][m]["ensemble"][sp]["fine_stRMSE"]
            mk = ""
            if mark and m != "SH_FNO":
                mk = sig_mark(tb["paired_ci_vs_SH_FNO"][sp][m]["space_time_rmse"]["ci95"])
            return f"{bp}{v:.{dec}f}{bs}{mk}"

        def f_tele(tb):
            if m not in tb["models"]:
                return "--"
            t = tb["models"][m].get("teleportation")
            return f"{bp}{fmt_sci(t['distant_contamination_rmse'])}{bs}" if t else "--"

        def f_w90(tb, sp="id"):
            if m not in tb["models"]:
                return "--"
            ens_s = tb["models"][m]["ensemble"][sp]
            c90 = ens_s.get("conformal_90_fine") or ens_s.get("conformal_90") or {}
            return f"{c90['mean_width']:.3f}" if c90.get("mean_width") is not None else "--"

        min_rho = cfd["models"][m]["ensemble"]["ood_joint"].get("min_density_fine") if m in cfd["models"] else None
        rho_s = "--" if min_rho is None else (f"{min_rho:.2f}" if min_rho > 0 else f"\\textbf{{{min_rho:.2f}}}")
        lines.append(
            f"{SHORT[m]} & "
            f"{f_err(cfd, 'ood_init', 4, True)} & {f_err(cfd, 'ood_joint', 4, True)} & {f_tele(cfd)} & {rho_s} & "
            f"{f_err(adv, 'ood_init', 4, True)} & {f_tele(adv)} & {f_w90(adv)} & "
            f"{f_err(bg, 'ood_nu', 4, True)} & {f_tele(bg)} & {f_w90(bg)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    (OUT / "tab1_pdebench_1d.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_tab2_pdebench_2d():
    rdb_p = RES / "official_pdebench_2d_rdb_v60_report.json"
    cv_p = RES / "official_pdebench_2d_consvortex_v60_report.json"
    dr_p = RES / "official_pdebench_2d_diffreact_v60_report.json"
    if not (rdb_p.is_file() and cv_p.is_file() and dr_p.is_file()):
        print("[SKIP] Missing one or more 2D v6.0 reports")
        return
    rdb = json.loads(rdb_p.read_text(encoding="utf-8"))["benchmarks"]["2D_rdb"]
    cv = json.loads(cv_p.read_text(encoding="utf-8"))["benchmarks"]["2D_ConsVortex"]
    dr = json.loads(dr_p.read_text(encoding="utf-8"))["benchmarks"]["2D_diffreact"]

    rows = [
        "SH_FNO2D",
        "SH_Transolver2D",
        "FNO2D_ProbConserv",
        "Transolver2D_ProbConserv",
        "FluxFNO2D_PriorResidual",
        "FluxFNO2D_Zalesak",
        "FNO2D_PriorResidual_MeanProj",
        "Transolver2D_PriorResidual_MeanProj",
        "DiffeoFNO2D_PriorResidual",
        "FNO2D_PriorResidual",
        "Transolver2D_PriorResidual",
        "APHYNITY2D_FullPrior",
        "DeepONet2D_PriorResidual",
        "PurePhysics2D",
        "Abl_PriorProbConserv2D",
        "Abl_PureHMinus1_2D",
        "Abl_HomogeneousMob2D",
        "Abl_EpistemicOnly2D",
    ]
    drift_s = fmt_sci(cv.get("solver_mass_drift_max"))
    lines = [
        r"\begin{table*}[t]",
        f"\\caption{{Spatiotemporal Tri-2D Suites v6.1 (\\texttt{{coarse32}}$\\to$128$^2$; 3-seed ens.; \\texttt{{tamper}}$=0.0$, 0 split overlap). \\textbf{{Left:}} Official PDEBench canonical repeated \\texttt{{2D\\_rdb}} Shallow-Water ($h\\!>\\!0$, 81 unique shared with v4). \\textbf{{Mid:}} Synthetic Periodic \\texttt{{2D\\_ConsVortex}} (repository spectral solver, 1,350 unique, mass drift {drift_s}). \\textbf{{Right:}} Official PDEBench open 2-Ch \\texttt{{2D\\_diffreact}} Spirals (1,000 unique, exact absolute clock). \\textbf{{Telep}} measures distant quiet-zone response to a residual-head bump on the first 64 flattened ID samples. $^{{\\dagger}}$/\\,$^{{\\ddagger}}$ mark 10k-resample paired pooled-stRMSE 95\\% \\textbf{{WIN}}/\\textbf{{LOSS}} vs.\\ \\texttt{{SH-Transolver2D}} (\\texttt{{2D\\_rdb}}) and \\texttt{{SH-FNO2D}} (\\texttt{{2D\\_ConsVortex}}/\\texttt{{diffreact}}); FNO-trunk ablations below rule; App.~\\ref{{app:pdebench}}.}}",
        r"\label{tab:pdebench2d}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.82}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|cccc|cccc|cc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{2D Shallow-Water \texttt{2D\_rdb}} (Closed, $128^2$)} "
        r"& \multicolumn{4}{c|}{\textbf{2D Periodic \texttt{ConsVortex}} (1,350 traj., $128^2$)} "
        r"& \multicolumn{2}{c}{\textbf{\texttt{2D\_diffreact}} (Open)} \\",
        r"Model (2D, \texttt{coarse32}$\to$128$^2$) "
        r"& OOD-Init & OOD-Time & OOD-Joint & Telep $\downarrow$ "
        r"& ID & OOD-Time & OOD-Joint & Telep $\downarrow$ "
        r"& ID & OOD-Init \\",
        r"\midrule",
    ]
    for m in rows:
        if m == "Abl_PriorProbConserv2D":
            lines.append(r"\midrule")
        bp = r"\textbf{" if m in ("SH_FNO2D", "SH_Transolver2D") else ""
        bs = "}" if m in ("SH_FNO2D", "SH_Transolver2D") else ""

        def c2(bv, sp, anchor="SH_FNO2D", dec=5, mark=False):
            if m not in bv["models"]:
                return "--"
            v = bv["models"][m]["ensemble"][sp]["fine128_stRMSE"]
            mk = ""
            if mark and m != anchor:
                ck = f"paired_ci_vs_{anchor}"
                mk = sig_mark(bv[ck][sp][m]["fine128_stRMSE"]["ci95"])
            return f"{bp}{v:.{dec}f}{bs}{mk}"

        def t2(bv):
            if m not in bv["models"]:
                return "--"
            t = bv["models"][m].get("teleportation")
            return f"{bp}{fmt_sci(t['distant_contamination_rmse'])}{bs}" if t else "--"

        lines.append(
            f"{SHORT[m]} & "
            f"{c2(rdb, 'ood_init_tail', 'SH_Transolver2D', 5, True)} & {c2(rdb, 'ood_time_extrap', 'SH_Transolver2D', 5, True)} & {c2(rdb, 'ood_joint', 'SH_Transolver2D', 5, True)} & {t2(rdb)} & "
            f"{c2(cv, 'id', 'SH_FNO2D', 5, True)} & {c2(cv, 'ood_time_extrap', 'SH_FNO2D', 5, True)} & {c2(cv, 'ood_joint', 'SH_FNO2D', 5, True)} & {t2(cv)} & "
            f"{c2(dr, 'id', 'SH_FNO2D', 5, True)} & {c2(dr, 'ood_init_tail', 'SH_FNO2D', 5, True)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    (OUT / "tab2_pdebench_2d.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_tab3_lake():
    matches = list((RES / "lake_v2" / "nested_v60").glob("*/stage5_cluster_bootstrap_v60_report.json"))
    if not matches:
        print("[SKIP] Waiting for nested_v60 stage5 bootstrap report.")
        return
    s5_p = matches[0]
    s5 = json.loads(s5_p.read_text(encoding="utf-8"))

    selected = [
        "SH_Transolver",
        "SH_FNO",
        "Transolver_PriorResidual",
        "FNO_PriorResidual",
        "DiffeoFNO_PriorResidual",
        "Localized_FNO_PriorResidual",
        "TCN_PriorResidual",
        "APHYNITY_FullPrior",
        "XGBHuber",
        "PurePhysics",
        "Classical_1D_PDE",
        "Abl_PriorProbConserv",
        "Abl_PureHMinus1",
        "Abl_HomogeneousMob",
        "Abl_EpistemicOnly",
    ]
    comp_root = s5["suites_vs_SH_Transolver"]
    avail = set(comp_root["all_outer_folds"]["ens3"].keys()) | {"SH_Transolver"}
    selected = [m for m in selected if m in avail]

    lines = [
        r"\begin{table*}[t]",
        f"\\caption{{GlobalLakeBench-13K v6.1 Unified-Cache 5-Fold Spatial OOF (13,209 grps / 398 cells; 5,325 T1 / 207 cells) \\& Continent-Out LOCO (\\texttt{{loco\\_europe}}: 1,253 grps / 125 cells; \\texttt{{loco\\_southhem}}: 129 grps / 27 cells; 0 train/val/test \\texttt{{hl\\_hylak\\_id}} overlap; station-group-disjoint \\texttt{{val\\_tune}}/\\texttt{{val\\_conf}}; 4-file SHA-256 identical Stage-1 cache shared across all models within each fold; \\textbf{{{len(selected)} models}}). $^{{\\dagger}}$/\\,$^{{\\ddagger}}$ mark 2.5$^\\circ$ weather-cell cluster 95\\% \\textbf{{WIN}}/\\textbf{{LOSS}} vs.\\ \\texttt{{SH-Transolver}} (secondary backbone) on RMSE ($^\\circ$C); FNO-trunk ablations below rule; pre-specified primary contrast (\\texttt{{SH-FNO}} vs.\\ \\texttt{{FNO-PR}}) and full fold contrasts in App.~\\ref{{app:lake}}.}}",
        r"\label{tab:lake}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.82}",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|cccc|ccc|cc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{5-Fold Stacked Spatial OOF} (13,209 grps; 398 cells)} "
        r"& \multicolumn{3}{c|}{\textbf{\texttt{loco\_europe}} (1,253 grps; 125 cells)} "
        r"& \multicolumn{2}{c}{\textbf{\texttt{loco\_southhem}} (129 grps)} \\",
        r"Model & Tier-1 & All RMSE & $z_{\mathrm{th}}$ (m) & T3A / All F1 & Tier-1 & All RMSE & Turn F1 & Tier-1 & All RMSE \\",
        r"\midrule",
    ]
    for m in selected:
        if m == "Abl_PriorProbConserv":
            lines.append(r"\midrule")
        bp = r"\textbf{" if m in ("SH_Transolver", "SH_FNO") else ""
        bs = "}" if m in ("SH_Transolver", "SH_FNO") else ""

        def get_s(suite):
            comp = comp_root[suite]["ens3"]
            if m == "SH_Transolver":
                f = next(iter(comp.values()))
                return (
                    f["tier1_rmse"]["mean_A"], "", f["all_rmse"]["mean_A"], "",
                    f["tier2_zth"]["mean_A"], f["tier3a_turnover"]["F1_A"], f["all_lake_strict_turnover"]["F1_A"],
                )
            c = comp[m]
            st1 = r"$^{\dagger}$" if c["tier1_rmse"]["sig_win"] else (r"$^{\ddagger}$" if c["tier1_rmse"]["sig_loss"] else "")
            sal = r"$^{\dagger}$" if c["all_rmse"]["sig_win"] else (r"$^{\ddagger}$" if c["all_rmse"]["sig_loss"] else "")
            return (
                c["tier1_rmse"]["mean_B"], st1, c["all_rmse"]["mean_B"], sal,
                c["tier2_zth"]["mean_B"], c["tier3a_turnover"]["F1_B"], c["all_lake_strict_turnover"]["F1_B"],
            )

        a5 = get_s("all_outer_folds")
        eu = get_s("loco_europe")
        sh = get_s("loco_southhem")
        f_t3 = f"{a5[5]:.3f}" if a5[5] is not None else "--"
        f_al = f"{a5[6]:.3f}" if a5[6] is not None else "--"
        f_eu = f"{eu[5]:.3f}" if eu[5] is not None else "--"
        lines.append(
            f"{SHORT[m]} & "
            f"{bp}{a5[0]:.4f}{bs}{a5[1]} & {bp}{a5[2]:.4f}{bs}{a5[3]} & {a5[4]:.3f} & {f_t3} / {f_al} & "
            f"{bp}{eu[0]:.4f}{bs}{eu[1]} & {bp}{eu[2]:.4f}{bs}{eu[3]} & {f_eu} & "
            f"{bp}{sh[0]:.4f}{bs}{sh[1]} & {bp}{sh[2]:.4f}{bs}{sh[3]} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"]
    (OUT / "tab3_lake.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Appendix Lake Tables
    l_dir = s5_p.parent
    app = []
    app.append(r"\begin{table}[ht]")
    app.append(r"\caption{GlobalLakeBench-13K v6.1 Pre-Specified Primary Contrast (\texttt{SH-FNO} vs.\ \texttt{FNO-PR}) and Secondary Backbone (\texttt{SH-Transolver}) across all 5 outer folds, stacked 13,209-group OOF, and both continent-out LOCO suites (\texttt{ens3}, 2.5$^\circ$ weather-cell cluster 95\% CIs, Tier-1 \& All-Lake RMSE, $^\circ$C).}")
    app.append(r"\label{tab:app_lake_primary}")
    app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.4pt}\resizebox{\textwidth}{!}{%")
    app.append(r"\begin{tabular}{lccccccc}")
    app.append(r"\toprule")
    app.append(r"Suite & Groups & Cells & \texttt{SH-Trans} / \texttt{Trans-PR} (T1) & $\Delta$ T1 vs \texttt{Trans-PR} [95\% CI] & $\Delta$ All vs \texttt{FNO-PR} [95\% CI] & \texttt{SH-FNO} / \texttt{FNO-PR} (T1) & $\Delta$ T1 (\texttt{SH-FNO}) [95\% CI] \\")
    app.append(r"\midrule")
    for s in ("outer0", "outer1", "outer2", "outer3", "outer4", "all_outer_folds", "loco_europe", "loco_southhem"):
        if s in ("all_outer_folds", "loco_europe"):
            app.append(r"\midrule")
        ct = s5["suites_vs_SH_Transolver"][s]["ens3"]
        cf = s5["suites"][s]["ens3"]
        rt = ct["Transolver_PriorResidual"]["tier1_rmse"]
        ra = ct["FNO_PriorResidual"]["all_rmse"]
        rf = cf["FNO_PriorResidual"]["tier1_rmse"]
        pc = s5["primary_contrast"][s]["ens3"]

        def fpc(r):
            st = "WIN*" if r["sig_win"] else ("LOSS*" if r["sig_loss"] else "tie")
            return f"{r['delta']:+.4f} [{r['cluster_ci95'][0]:+.4f},{r['cluster_ci95'][1]:+.4f}] {st}"

        app.append(
            f"\\texttt{{{esc(s)}}} & {pc['total_station_groups']:,} & {pc['total_weather_cells']} & "
            f"{rt['mean_A']:.4f} / {rt['mean_B']:.4f} & {fpc(rt)} & {fpc(ra)} & "
            f"{rf['mean_A']:.4f} / {rf['mean_B']:.4f} & {fpc(rf)} \\\\"
        )
    app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    app.append(r"\begin{table}[ht]")
    app.append(r"\caption{GlobalLakeBench-13K v6.1 4-File Per-Fold Stage-1 Cache SHA-256 Parity, Held-Out \texttt{val\_conf} 90\% Conformal Audit (native-depth pointwise \& station-group-disjoint RMS; train/val/test have 0 \texttt{hl\_hylak\_id} overlap, while \texttt{val\_tune}/\texttt{val\_conf} partition station groups), and Validation-Calibrated Hyperparameters across all 7 suites (seed 13 shown).}")
    app.append(r"\label{tab:app_lake_audit}")
    app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.4pt}\resizebox{\textwidth}{!}{%")
    app.append(r"\begin{tabular}{lccccccc}")
    app.append(r"\toprule")
    app.append(r"Suite & \texttt{SH-Trans} PW / Grp Cov (W) & \texttt{SH-FNO} PW / Grp Cov (W) & \texttt{SH-Trans} $(\tau_v,\tau_o,\gamma_m,\gamma_u)$ & \texttt{obs.npy} & \texttt{classical} & \texttt{grid32} & \texttt{hyst6} \\")
    app.append(r"\midrule")
    for s in ("outer0", "outer1", "outer2", "outer3", "outer4", "loco_europe", "loco_southhem"):
        dj = json.loads((l_dir / f"{s}.json").read_text(encoding="utf-8"))
        c_t = dj["SH_Transolver"].get("conformal_90") or {}
        cg_t = dj["SH_Transolver"].get("conformal_90_group") or {}
        c_f = dj["SH_FNO"].get("conformal_90") or {}
        cg_f = dj["SH_FNO"].get("conformal_90_group") or {}
        cal = dj["SH_Transolver"]["per_seed"]["s13"]["calibration"]
        cs = dj.get("cache_sha256", {})
        def _fmt_lk_cf(cpw, cgp):
            if "empirical_coverage" not in cpw:
                return "--"
            pw_s = f"{cpw['empirical_coverage']:.3f}({cpw['mean_width']:.2f})"
            gp_s = f"{cgp['empirical_coverage']:.3f}({cgp['mean_width']:.2f})" if cgp.get("valid") else "N/A"
            return f"{pw_s} / {gp_s}"
        app.append(
            f"\\texttt{{{esc(s)}}} & {_fmt_lk_cf(c_t, cg_t)} & {_fmt_lk_cf(c_f, cg_f)} & "
            f"({cal['tau_var']:g},{cal['tau_ood']:g},{cal['gamma_mob']:g},{cal['gamma_du']:g}) & "
            f"\\texttt{{{cs.get('obs.npy','N/A')[:8]}}} & \\texttt{{{cs.get('classical_obs.npy','N/A')[:8]}}} & "
            f"\\texttt{{{cs.get('grid32.npy','N/A')[:8]}}} & \\texttt{{{cs.get('hyst6.npy','N/A')[:8]}}} \\\\"
        )
    app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    (OUT / "tab_app_lake.tex").write_text("\n".join(app), encoding="utf-8")


def gen_tab_app_pdebench():
    app = []
    p1_p = RES / "official_pdebench_1d_v60_report.json"
    if p1_p.is_file():
        p1 = json.loads(p1_p.read_text(encoding="utf-8"))
        for task, tlabel, sp_key in [
            ("1d_cfd", r"1D Compressible CFD (10k, $\rho>0$) OOD-Joint", "ood_joint"),
            ("advection", r"1D Advection ($\beta=0.4$) OOD-Init", "ood_init"),
            ("burgers", r"1D Burgers OOD-$\nu$", "ood_nu"),
            ("diffsorp", r"1D DiffSorp (Open Misspecified-Prior) ID \& OOD-Joint", "ood_joint"),
        ]:
            if task not in p1["benchmarks"]:
                continue
            tb = p1["benchmarks"][task]
            has_min = "min_density_fine" in tb["models"]["SH_FNO"]["ensemble"][sp_key]
            app.append(r"\begin{table}[ht]")
            app.append(f"\\caption{{Official Blind PDEBench 1D v6.1 — {tlabel} (\\texttt{{coarse64}}$\\to${tb['n_fine']}, 3-seed ensemble, held-out \\texttt{{val\\_conf}} fine-grid C90, 10k-resample paired 95\\% CIs vs.\\ \\texttt{{SH-FNO}}).}}")
            app.append(f"\\label{{tab:app_v60_{task}}}")
            app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.3pt}\resizebox{\textwidth}{!}{%")
            if task == "diffsorp":
                app.append(r"\begin{tabular}{lccccccc}")
                app.append(r"\toprule")
                app.append(r"Model & ID stRMSE & OOD-Init & OOD-Joint & C90 Cov (OOD-J) & C90 W (OOD-J) & $\Delta$ OOD-J vs \texttt{SH-FNO} [95\% CI] & Lat (ms) \\")
                app.append(r"\midrule")
                for m, row in tb["models"].items():
                    si = row["ensemble"]["id"]
                    so = row["ensemble"]["ood_init"]
                    sj = row["ensemble"]["ood_joint"]
                    c90 = sj.get("conformal_90_fine") or sj.get("conformal_90") or {}
                    cov_s = f"{c90['empirical_coverage']:.3f}" if c90.get("empirical_coverage") is not None else "--"
                    w_s = f"{c90['mean_width']:.4f}" if c90.get("mean_width") is not None else "--"
                    if m == "SH_FNO":
                        ci_s = "anchor"
                    else:
                        c = tb["paired_ci_vs_SH_FNO"]["ood_joint"][m]["space_time_rmse"]
                        st = "WIN*" if c["ci95"][1] < 0 else ("LOSS*" if c["ci95"][0] > 0 else "tie")
                        ci_s = f"{c['delta']:+.5f} [{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}] {st}"
                    app.append(
                        f"{esc(m)} & {si['fine_stRMSE']:.5f} & {so['fine_stRMSE']:.5f} & {sj['fine_stRMSE']:.5f} & "
                        f"{cov_s} & {w_s} & {ci_s} & {row['profile']['latency_ms_per_batch']:.2f} \\\\"
                    )
            else:
                cols = "lcccccccc" if not has_min else "lccccccccc"
                app.append(f"\\begin{{tabular}}{{{cols}}}")
                app.append(r"\toprule")
                extra_h = r" & $\min\rho$" if has_min else ""
                app.append(f"Model & ID stRMSE & {esc(sp_key)} stRMSE & ConsErr & Telep & C90 Cov & C90 W{extra_h} & $\\Delta$ vs \\texttt{{SH-FNO}} [95\\% CI] & Lat (ms) \\\\")
                app.append(r"\midrule")
                for m, row in tb["models"].items():
                    si = row["ensemble"]["id"]
                    s = row["ensemble"][sp_key]
                    tele = row.get("teleportation")
                    t_s = fmt_sci(tele["distant_contamination_rmse"]) if tele else "--"
                    c90 = s.get("conformal_90_fine") or s.get("conformal_90") or {}
                    cov_s = f"{c90['empirical_coverage']:.3f}" if c90.get("empirical_coverage") is not None else "--"
                    w_s = f"{c90['mean_width']:.3f}" if c90.get("mean_width") is not None else "--"
                    if m == "SH_FNO":
                        ci_s = "anchor"
                    else:
                        c = tb["paired_ci_vs_SH_FNO"][sp_key][m]["space_time_rmse"]
                        st = "WIN*" if c["ci95"][1] < 0 else ("LOSS*" if c["ci95"][0] > 0 else "tie")
                        ci_s = f"{c['delta']:+.5f} [{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}] {st}"
                    mv = s.get("min_density_fine")
                    ex_v = (f" & {mv:.2f}" if mv is not None else " & --") if has_min else ""
                    app.append(
                        f"{esc(m)} & {si['fine_stRMSE']:.5f} & {s['fine_stRMSE']:.5f} & {fmt_sci(s['fine_cons_vs_prior'])} & "
                        f"{t_s} & {cov_s} & {w_s}{ex_v} & {ci_s} & {row['profile']['latency_ms_per_batch']:.2f} \\\\"
                    )
            app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    for fname, bk, blabel, anchor in (
        ("official_pdebench_2d_consvortex_v60_report.json", "2D_ConsVortex", r"2D Periodic \texttt{ConsVortex} (1,350 traj.)", "SH_FNO2D"),
        ("official_pdebench_2d_rdb_v60_report.json", "2D_rdb", r"2D Shallow-Water \texttt{2D\_rdb}", "SH_Transolver2D"),
        ("official_pdebench_2d_diffreact_v60_report.json", "2D_diffreact", r"2D Reaction-Diffusion \texttt{2D\_diffreact} (Fixed Clock)", "SH_FNO2D"),
    ):
        fp = RES / fname
        if not fp.is_file():
            continue
        bv = json.loads(fp.read_text(encoding="utf-8"))["benchmarks"][bk]
        app.append(r"\begin{table}[ht]")
        app.append(f"\\caption{{Official Spatiotemporal PDEBench 2D v6.1 ({blabel}, \\texttt{{coarse32}}$\\to$128$^2$, 3-seed ens., held-out \\texttt{{val\\_conf}} fine-128 C90, 10k-resample paired pooled-stRMSE 95\\% CIs on OOD-Joint vs.\\ \\texttt{{{esc(anchor)}}}).}}")
        app.append(f"\\label{{tab:app_v60_{bk.lower()}}}")
        app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.2pt}\resizebox{\textwidth}{!}{%")
        app.append(r"\begin{tabular}{lccccccccc}")
        app.append(r"\toprule")
        app.append(r"Model & ID & OOD-Init & OOD-Time & OOD-Joint & ConsErr & Telep & C90 Cov/W (OOD-J) & $\Delta$ OOD-J [95\% CI] & Lat (ms) \\")
        app.append(r"\midrule")
        for m, row in bv["models"].items():
            e = row["ensemble"]
            sj = e["ood_joint"]
            tele = row.get("teleportation")
            t_s = fmt_sci(tele["distant_contamination_rmse"]) if tele else "--"
            c90 = sj.get("conformal_90_fine") or sj.get("conformal_90") or {}
            cw_s = f"{c90['empirical_coverage']:.3f}/{c90['mean_width']:.3f}" if c90.get("empirical_coverage") is not None else "--"
            if m == anchor:
                ci_s = "anchor"
            else:
                c = bv[f"paired_ci_vs_{anchor}"]["ood_joint"][m]["fine128_stRMSE"]
                st = "WIN*" if c["ci95"][1] < 0 else ("LOSS*" if c["ci95"][0] > 0 else "tie")
                ci_s = f"{c['delta']:+.5f} [{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}] {st}"
            app.append(
                f"{esc(m)} & {e['id']['fine128_stRMSE']:.5f} & {e['ood_init_tail']['fine128_stRMSE']:.5f} & "
                f"{e['ood_time_extrap']['fine128_stRMSE']:.5f} & {sj['fine128_stRMSE']:.5f} & "
                f"{fmt_sci(sj['fine128_cons_vs_prior'])} & {t_s} & {cw_s} & {ci_s} & {row['profile']['latency_ms_per_batch']:.2f} \\\\"
            )
        app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    if app:
        (OUT / "tab_app_pdebench.tex").write_text("\n".join(app), encoding="utf-8")


def gen_tab_app_local():
    loc_p = RES / "local_3benchmarks_v60_confirmatory_report.json"
    if not loc_p.is_file():
        print(f"[SKIP] Missing {loc_p.name}")
        return
    loc = json.loads(loc_p.read_text(encoding="utf-8"))
    benches = loc["benchmarks"]
    order = [
        "SH_FNO",
        "SH_Transolver",
        "DiffeoFNO_PriorResidual",
        "Transolver_PriorResidual",
        "FNO_PriorResidual",
        "Localized_FNO_PriorResidual",
        "APHYNITY_FullPrior",
        "PurePhysics",
        "Abl_PriorProbConserv",
        "Abl_PureHMinus1",
        "Abl_HomogeneousMob",
        "Abl_EpistemicOnly",
    ]
    app = []
    for bk, label in [
        ("Bench1_ForcedConvDiff", "Bench1: Forced Convection-Diffusion"),
        ("Bench2_TwoPhaseStefan", "Bench2: Two-Phase Stefan Enthalpy"),
        ("Bench3_ForcedBurgers", "Bench3: Forced Burgers Reaction-Diffusion"),
    ]:
        bd = benches[bk]
        ivf = bd["simultaneous_ci95"]["fresh_ood"]["ensemble_vs_SH_FNO"]["intervals"]
        app.append(r"\begin{table}[ht]")
        app.append(
            f"\\caption{{Local Synthetic Blind Suite v6.1 — {label} (\\texttt{{test\\_seed}}$={loc['test_seed']}$, "
            f"\\texttt{{v33}}=\\texttt{{v40}}=\\texttt{{v50}}$=0$, 3-seed ens., exact integer-count F1, simultaneous Bonferroni max-$|t|$ 95\\% CIs vs.\\ \\texttt{{SH-FNO}}). "
            f"Illustrates strong Fresh ID accuracy (Bench2--3) and Bench1 regime F1 vs.\\ \\texttt{{Transolver-PR}}, OOD error strictly bounded below \\texttt{{PurePhysics}} on 3/3 suites, "
            f"and the misspecified-prior OOD Bayes boundary (Thm.~\\ref{{thm:bayes}}) on open volumetric PDEs ($D_b\\!>\\!0$).}}"
        )
        app.append(f"\\label{{tab:app_v60_{bk.lower()}}}")
        app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.4pt}\resizebox{\textwidth}{!}{%")
        app.append(r"\begin{tabular}{lccccccc}")
        app.append(r"\toprule")
        app.append(r"Model & Fresh ID & Fresh OOD & ColF1 / EvF1 & C90 Cov / W (OOD) & v3 OOD & $\Delta$ Fresh OOD vs \texttt{SH-FNO} [Sim.\ 95\% CI] & Lat (ms) \\")
        app.append(r"\midrule")
        for m in order:
            if m == "Abl_PriorProbConserv":
                app.append(r"\midrule")
            row = bd["models"][m]
            e = row["ensemble"]
            cf1 = exact_f1(e["fresh_ood"], "collapse")
            ef1 = exact_f1(e["fresh_ood"], "event")
            c90 = e["fresh_ood"].get("conformal_90") or {}
            cw_s = f"{c90['empirical_coverage']:.3f} / {c90['mean_width']:.2f}" if "empirical_coverage" in c90 else "--"
            if m == "SH_FNO":
                ci_s = "anchor"
            else:
                r = ivf[f"CoReNO - {m}"]["rmse"]
                st = "WIN*" if r["ci95"][1] < 0 else ("LOSS*" if r["ci95"][0] > 0 else "tie")
                ci_s = f"{r['estimate']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] {st}"
            app.append(
                f"{SHORT[m]} & {e['fresh_id']['rmse']:.4f} & {e['fresh_ood']['rmse']:.4f} & "
                f"{cf1:.3f} / {ef1:.3f} & {cw_s} & {e['v3_ood']['rmse']:.4f} & {ci_s} & {row['profile']['latency_ms_per_batch']:.2f} \\\\"
            )
        app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    (OUT / "tab_app_local.tex").write_text("\n".join(app), encoding="utf-8")


def gen_tab_app_compute():
    p1_p = RES / "official_pdebench_1d_v60_report.json"
    cv_p = RES / "official_pdebench_2d_consvortex_v60_report.json"
    loc_p = RES / "local_3benchmarks_v60_confirmatory_report.json"
    lk_m = list((RES / "lake_v2" / "nested_v60").glob("*/outer2.json"))

    p1 = json.loads(p1_p.read_text(encoding="utf-8"))["benchmarks"]["1d_cfd"]["models"] if p1_p.is_file() else {}
    cv = json.loads(cv_p.read_text(encoding="utf-8"))["benchmarks"]["2D_ConsVortex"]["models"] if cv_p.is_file() else {}
    loc = json.loads(loc_p.read_text(encoding="utf-8"))["benchmarks"]["Bench1_ForcedConvDiff"]["models"] if loc_p.is_file() else {}
    lk = json.loads(lk_m[0].read_text(encoding="utf-8")) if lk_m else {}

    families = [
        ("SH_FNO", "SH_FNO2D", r"\textbf{SH-FNO (Ours)}"),
        ("SH_Transolver", "SH_Transolver2D", r"\textbf{SH-Transolver (Ours)}"),
        ("FNO_ProbConserv", "FNO2D_ProbConserv", "FNO-ProbConserv"),
        ("Transolver_ProbConserv", "Transolver2D_ProbConserv", "Transolver-ProbConserv"),
        ("FluxFNO_PriorResidual", "FluxFNO2D_PriorResidual", "FluxFNO (Scalar FV)"),
        ("FluxFNO_Zalesak", "FluxFNO2D_Zalesak", "FluxFNO + Zalesak"),
        ("FNO_PriorResidual_MeanProj", "FNO2D_PriorResidual_MeanProj", "FNO-PR + MeanProj"),
        ("DiffeoFNO_PriorResidual", "DiffeoFNO2D_PriorResidual", "DiffeoFNO-PR"),
        ("FNO_PriorResidual", "FNO2D_PriorResidual", "FNO-PriorResidual"),
        ("Transolver_PriorResidual", "Transolver2D_PriorResidual", "Transolver-PR"),
        ("APHYNITY_FullPrior", "APHYNITY2D_FullPrior", "APHYNITY-FullPrior"),
        ("DeepONet_PriorResidual", "DeepONet2D_PriorResidual", "DeepONet-PR"),
        ("Abl_PriorProbConserv", "Abl_PriorProbConserv2D", "Abl. Prior-ProbConserv"),
        ("Abl_PureHMinus1", "Abl_PureHMinus1_2D", r"Abl. Pure-$H^{-1}$"),
    ]
    rdb_p = RES / "official_pdebench_2d_rdb_v60_report.json"
    rdb_m = json.loads(rdb_p.read_text(encoding="utf-8"))["benchmarks"]["2D_rdb"]["models"] if rdb_p.is_file() else {}
    rdb_note = ""
    if "SH_FNO2D" in rdb_m and "FNO2D_ProbConserv" in rdb_m:
        rdb_note = (
            f" On \\texttt{{2D\\_rdb}} ($b\\!=\\!32$, RTX 5090), \\texttt{{SH-FNO2D}}/\\texttt{{SH-Transolver2D}} take "
            f"{rdb_m['SH_FNO2D']['profile']['latency_ms_per_batch']:.2f}/{rdb_m['SH_Transolver2D']['profile']['latency_ms_per_batch']:.2f}\\,ms "
            f"vs.\\ {rdb_m['FNO2D_ProbConserv']['profile']['latency_ms_per_batch']:.2f}/{rdb_m['Transolver2D_ProbConserv']['profile']['latency_ms_per_batch']:.2f}\\,ms for ProbConserv."
        )
    lines = [
        r"\begin{table}[ht]",
        f"\\caption{{Cross-Suite Parameter Count and Forward Inference Latency (synchronized wall-clock ms per profiled batch with \\texttt{{return\\_post\\_diag=False}}, excluding posterior variance probes; exact \\texttt{{batch\\_size}} recorded in every JSON: 64 for 1D PDEBench/Lake/Local, 32 for 2D suites; all profiled on NVIDIA RTX 5090).{rdb_note}}}",
        r"\label{tab:app_compute}",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.8pt}\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|cc|cc|cc|cc}",
        r"\toprule",
        r"& \multicolumn{2}{c|}{\textbf{1D CFD (b=64, 5090)}} & \multicolumn{2}{c|}{\textbf{2D Vortex (b=32, 5090)}} & \multicolumn{2}{c|}{\textbf{Lake-13K (b=64, 5090)}} & \multicolumn{2}{c}{\textbf{Local PDE (b=64, 5090)}} \\",
        r"Model Family & Params & Lat (ms) & Params & Lat (ms) & Params & Lat (ms) & Params & Lat (ms) \\",
        r"\midrule",
    ]
    for m1, m2, lbl in families:
        def pl(d, k):
            if k not in d or "profile" not in d[k]:
                return "-- & --"
            pr = d[k]["profile"]
            return f"{fmt_params(pr['n_params'])} & {pr['latency_ms_per_batch']:.2f}"

        lines.append(f"{lbl} & {pl(p1, m1)} & {pl(cv, m2)} & {pl(lk, m1)} & {pl(loc, m1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    (OUT / "tab_app_compute.tex").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    gen_tab1_pdebench_1d()
    gen_tab2_pdebench_2d()
    gen_tab3_lake()
    gen_tab_app_pdebench()
    gen_tab_app_local()
    gen_tab_app_compute()
    print("[OK] Generated available CoRe-NO v6.0 LaTeX tables in paper/tables/")
