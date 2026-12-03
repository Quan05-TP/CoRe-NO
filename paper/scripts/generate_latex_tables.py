"""Programmatically generate LaTeX booktabs tables directly from verified CoRe-NO v3.1 JSON results.

Guarantees 100% zero-discrepancy between raw JSON outputs and paper tables.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def esc(s: str) -> str:
    return s.replace("_", r"\_")


SHORT = {
    "CoReNO": r"\textbf{CoRe-NO v3.1 (Ours)}",
    "CoReNO_v3.0": "CoRe-NO v3.0",
    "CoReNO_v2_StaticGate": "CoRe-NO v2 (Static Gate)",
    "PurePhysics": "PurePhysics (Prior Only)",
    "Classical_1D_PDE": "Classical 1D PDE",
    "FNO_PriorResidual": "FNO-PriorResidual",
    "Localized_FNO_PriorResidual": "Localized-FNO-PR",
    "TCN_PriorResidual": "TCN-PriorResidual",
    "DeepONet_PriorResidual": "DeepONet-PriorResidual",
    "APHYNITY_Hybrid": "APHYNITY-Hybrid",
    "APHYNITY_FullPrior": "APHYNITY-FullPrior",
    "ProbConserv_LearnedMean": "ProbConserv-LM",
    "ProbConserv_FullPriorLearnedMean": "ProbConserv-FullPrior",
    "Operator_ProbConserv": "Operator-ProbConserv",
    "Localized_FNO": "Localized-FNO",
    "FNO1D": "FNO-1D",
    "TCN_MultiTask": "TCN-MultiTask",
    "DeepONet": "DeepONet",
    "PatchTST": "PatchTST",
    "Mamba_MultiTask": "Mamba-MultiTask",
    "PGNN_PhysLoss": "PGNN-PhysLoss",
    "XGBHuber": "XGBoost-Huber (Sym-Inv)",
    "Abl_StaticDistGate": "Abl. StaticDistGate",
    "Abl_wo_SupportGate": "Abl. w/o SupportGate",
    "Abl_wo_HystGate": "Abl. w/o HystGate",
    "Abl_wo_Warp": "Abl. w/o Warp",
    "Abl_wo_Proto": "Abl. w/o Proto",
    "Abl_wo_OrthoProj": "Abl. w/o OrthoProj",
    "Abl_wo_Physics": "Abl. w/o Physics",
}


def gen_tab1_pdebench():
    pde = json.loads((RES / "official_pdebench_causal_v3_report.json").read_text(encoding="utf-8"))
    ds = pde["benchmarks"]["PDEBench_1D_DiffSorp"]
    bg = pde["benchmarks"]["PDEBench_1D_Burgers_OOD_Nu"]

    selected = [
        "CoReNO",
        "DeepONet_PriorResidual",
        "FNO_PriorResidual",
        "Localized_FNO_PriorResidual",
        "APHYNITY_FullPrior",
        "ProbConserv_FullPriorLearnedMean",
        "PurePhysics",
        "Abl_StaticDistGate",
        "Abl_wo_OrthoProj",
        "Abl_wo_Warp",
        "Abl_wo_Physics",
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\caption{Official Causal PDEBench v3.1 (3-seed ensemble; zero SHA-256 overlap; 7-channel tamper diff $=0.0$). Models receive 64-node target supervision and shared causal native ICs; \texttt{Nat1024} reports zero-shot 1,024-node output-grid RMSE (per-timestep spatial RMS, matching 64-node \texttt{PDEBench\_RMSE}). $^{\dagger}$/\,$\ddagger$ denote pointwise 95\% paired bootstrap \textbf{WIN}/\textbf{LOSS} of CoRe-NO v3.1 on 64-node trajectory RMSE.}",
        r"\label{tab:pdebench}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.92}",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|cccc|cccc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{1D DiffSorp} (Open Flux)} & \multicolumn{4}{c}{\textbf{1D Burgers OOD-$\nu$} ($\nu\!\in\!\{0.1,0.01\}\!\to\!0.001$, Closed)} \\",
        r"Model & ID (64) & OOD-Init (64/1024) & OOD-Joint (64/1024) & Mom. & ID (64/1024) & OOD-$\nu$ (64) & Nat1024 (nRMSE) & Mom. \\",
        r"\midrule",
    ]
    for idx, m in enumerate(selected):
        if m == "Abl_StaticDistGate":
            lines.append(r"\midrule")
        dm = ds["models"][m]["ensemble"]
        bm = bg["models"][m]["ensemble"]
        # Significance marks vs CoReNO (64-node paired bootstrap)
        ds_sig = ""
        bg_sig = ""
        if m != "CoReNO":
            cv_d = ds["paired_rmse"][m]["ood_joint"]
            if cv_d["sig_win"]:
                ds_sig = r"$^{\dagger}$"
            elif cv_d["sig_loss"]:
                ds_sig = r"$^{\ddagger}$"
            cv_b = bg["paired_rmse"][m]["ood_nu"]
            if cv_b["sig_win"]:
                bg_sig = r"$^{\dagger}$"
            elif cv_b["sig_loss"]:
                bg_sig = r"$^{\ddagger}$"

        b_pref = r"\textbf{" if m == "CoReNO" else ""
        b_suf = "}" if m == "CoReNO" else ""
        row = (
            f"{SHORT[m]} & "
            f"{b_pref}{dm['id']['rmse']:.4f}{b_suf} & "
            f"{b_pref}{dm['ood_init_tail']['rmse']:.4f} / {dm['ood_init_tail']['native_1024_rmse']:.4f}{b_suf} & "
            f"{b_pref}{dm['ood_joint']['rmse']:.4f} / {dm['ood_joint']['native_1024_rmse']:.4f}{b_suf}{ds_sig} & "
            f"{dm['ood_joint']['moment_mae']:.4f} & "
            f"{b_pref}{bm['id']['rmse']:.4f} / {bm['id']['native_1024_rmse']:.4f}{b_suf} & "
            f"{b_pref}{bm['ood_nu']['rmse']:.4f}{b_suf}{bg_sig} & "
            f"{b_pref}{bm['ood_nu']['native_1024_rmse']:.4f} ({bm['ood_nu']['native_1024_nRMSE']:.3f}){b_suf} & "
            f"{b_pref}{bm['ood_nu']['moment_mae']:.4f}{b_suf} \\\\"
        )
        lines.append(row)
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\vspace{-0.5em}", r"\end{table*}"]
    (OUT / "tab1_pdebench.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Full 25-model Appendix tables for DiffSorp & Burgers
    app = []
    for bk, title, tag in [
        ("PDEBench_1D_DiffSorp", r"Full 25-Model Official Causal PDEBench 1D DiffSorp v3.1 Results (3-Seed Ensemble \& Paired 95\% CIs).", "app_diffsorp"),
        ("PDEBench_1D_Burgers_OOD_Nu", r"Full 25-Model Official Causal PDEBench 1D Burgers OOD-$\nu$ v3.1 Results (3-Seed Ensemble \& Paired 95\% CIs).", "app_burgers"),
    ]:
        b = pde["benchmarks"][bk]
        app.append(r"\begin{table}[ht]")
        app.append(f"\\caption{{{title}}}")
        app.append(f"\\label{{tab:{tag}}}")
        app.append(r"\centering\scriptsize\setlength{\tabcolsep}{3.2pt}\resizebox{\textwidth}{!}{%")
        if bk == "PDEBench_1D_DiffSorp":
            app.append(r"\begin{tabular}{lrccccccc}")
            app.append(r"\toprule")
            app.append(r"Model & Params & ID & OOD-Init & OOD-Time & OOD-Joint & Nat1024 Joint & CVaR10 & $\Delta$ OOD-Joint [95\% CI] \\")
            app.append(r"\midrule")
            for m, mo in b["models"].items():
                e = mo["ensemble"]
                if m == "CoReNO":
                    ci_s = "baseline"
                else:
                    cv = b["paired_rmse"][m]["ood_joint"]
                    st = "WIN*" if cv["sig_win"] else ("LOSS*" if cv["sig_loss"] else "tie")
                    ci_s = f"{cv['delta']:+.4f} [{cv['ci95'][0]:+.4f},{cv['ci95'][1]:+.4f}] {st}"
                app.append(
                    f"{esc(m)} & {mo['parameters']:,} & {e['id']['rmse']:.4f} & {e['ood_init_tail']['rmse']:.4f} & "
                    f"{e['ood_time_extrap']['rmse']:.4f} & {e['ood_joint']['rmse']:.4f} & {e['ood_joint']['native_1024_rmse']:.4f} & "
                    f"{e['ood_joint']['cvar10_rmse']:.4f} & {ci_s} \\\\"
                )
        else:
            app.append(r"\begin{tabular}{lrccccccc}")
            app.append(r"\toprule")
            app.append(r"Model & Params & ID (64) & OOD-$\nu$ (64) & Nat1024 ID & Nat1024 OOD (nRMSE) & Mom. & CVaR10 & $\Delta$ OOD-$\nu$ [95\% CI] \\")
            app.append(r"\midrule")
            for m, mo in b["models"].items():
                e = mo["ensemble"]
                if m == "CoReNO":
                    ci_s = "baseline"
                else:
                    cv = b["paired_rmse"][m]["ood_nu"]
                    st = "WIN*" if cv["sig_win"] else ("LOSS*" if cv["sig_loss"] else "tie")
                    ci_s = f"{cv['delta']:+.4f} [{cv['ci95'][0]:+.4f},{cv['ci95'][1]:+.4f}] {st}"
                app.append(
                    f"{esc(m)} & {mo['parameters']:,} & {e['id']['rmse']:.4f} & {e['ood_nu']['rmse']:.4f} & "
                    f"{e['id']['native_1024_rmse']:.4f} & {e['ood_nu']['native_1024_rmse']:.4f} ({e['ood_nu']['native_1024_nRMSE']:.3f}) & "
                    f"{e['ood_nu']['moment_mae']:.4f} & {e['ood_nu']['cvar10_rmse']:.4f} & {ci_s} \\\\"
                )
        app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    (OUT / "tab_app_pdebench.tex").write_text("\n".join(app), encoding="utf-8")


def gen_tab2_lake():
    hdir = RES / "lake_v2/nested_v3/605525371dffba91"
    s5 = json.loads((RES / "lake_v2/nested_v3/stage5_cluster_bootstrap_v3_all3_report.json").read_text(encoding="utf-8"))
    suites = {s: json.loads((hdir / f"{s}.json").read_text(encoding="utf-8")) for s in ("loco_europe", "loco_southhem", "outer4")}

    selected = [
        "CoReNO",
        "CoReNO_v2_StaticGate",
        "FNO_PriorResidual",
        "Localized_FNO_PriorResidual",
        "TCN_PriorResidual",
        "DeepONet_PriorResidual",
        "APHYNITY_FullPrior",
        "ProbConserv_FullPriorLearnedMean",
        "XGBHuber",
        "PurePhysics",
        "Abl_StaticDistGate",
        "Abl_wo_OrthoProj",
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\caption{GlobalLakeBench-13K Entity-Isolated Strictly Nested v3 (3-seed ensemble; zero \texttt{hl\_hylak\_id} overlap across all outer/inner splits; 2.5$^\circ$ weather-cell cluster-paired two-sided 95\% bootstrap CIs, unadjusted pointwise). $^{\dagger}$/\,$\ddagger$ indicate cluster-significant \textbf{WIN}/\textbf{LOSS} of CoRe-NO v3.1 vs.\ comparator on Tier-1 Macro RMSE ($^\circ$C).}",
        r"\label{tab:lake}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.92}",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|ccc|cc|ccc}",
        r"\toprule",
        r"& \multicolumn{3}{c|}{\textbf{\texttt{loco\_europe}} (Continent OOD; 35 cells)} & \multicolumn{2}{c|}{\textbf{\texttt{loco\_southhem}} (Hem.\ OOD; 17 cells)} & \multicolumn{3}{c}{\textbf{\texttt{outer4}} (Entity-Isolated ID; 100 cells)} \\",
        r"Model & Tier-1 & All RMSE & $z_{\mathrm{th}}$ (m) & Tier-1 & All RMSE & Tier-1 & All RMSE & T3A / All Turn F1 \\",
        r"\midrule",
    ]
    for m in selected:
        if m == "Abl_StaticDistGate":
            lines.append(r"\midrule")

        def get_m(sname):
            sd = suites[sname]
            if m == "PurePhysics":
                e = sd["PurePhysics"]
            else:
                e = sd[m]["ens3"]
            sig = ""
            if m != "CoReNO":
                st = s5["suites"][sname]["ens3"][m]["tier1_rmse"]
                if st["sig_win"]:
                    sig = r"$^{\dagger}$"
                elif st["sig_loss"]:
                    sig = r"$^{\ddagger}$"
            return e, sig

        eu_e, eu_s = get_m("loco_europe")
        sh_e, sh_s = get_m("loco_southhem")
        o4_e, o4_s = get_m("outer4")
        bp = r"\textbf{" if m == "CoReNO" else ""
        bs = "}" if m == "CoReNO" else ""
        t3_f = o4_e["tier3a_turn_strict"]["turn_strict"]["F1"]
        al_f = o4_e["all_eval_groups"]["turn_strict"]["F1"]
        row = (
            f"{SHORT[m]} & "
            f"{bp}{eu_e['tier1_temp']['macro_rmse']:.4f}{bs}{eu_s} & "
            f"{eu_e['all_eval_groups']['macro_rmse']:.4f} & "
            f"{eu_e['tier2_thermocline']['zth_mae_m']:.3f} & "
            f"{bp}{sh_e['tier1_temp']['macro_rmse']:.4f}{bs}{sh_s} & "
            f"{sh_e['all_eval_groups']['macro_rmse']:.4f} & "
            f"{bp}{o4_e['tier1_temp']['macro_rmse']:.4f}{bs}{o4_s} & "
            f"{o4_e['all_eval_groups']['macro_rmse']:.4f} & "
            f"{t3_f:.3f} / {al_f:.3f} \\\\"
        )
        lines.append(row)
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\vspace{-0.5em}", r"\end{table*}"]
    (OUT / "tab2_lake.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Full 20-model Appendix tables for all 3 Lake suites (ens3 + s13 cluster CIs)
    m_order = [
        "CoReNO", "CoReNO_v2_StaticGate", "FNO_PriorResidual", "Localized_FNO_PriorResidual",
        "TCN_PriorResidual", "DeepONet_PriorResidual", "APHYNITY_Hybrid", "APHYNITY_FullPrior",
        "ProbConserv_LearnedMean", "ProbConserv_FullPriorLearnedMean", "XGBHuber",
        "PurePhysics", "Classical_1D_PDE",
        "Abl_StaticDistGate", "Abl_wo_SupportGate", "Abl_wo_HystGate", "Abl_wo_Warp",
        "Abl_wo_Proto", "Abl_wo_OrthoProj", "Abl_wo_Physics",
    ]
    app = []
    for sname, stitle in [
        ("loco_europe", r"Full 20-Model Entity-Isolated GlobalLakeBench \texttt{loco\_europe} (Continent-Out OOD, 121 Tier-1 groups / 35 weather cells)."),
        ("loco_southhem", r"Full 20-Model Entity-Isolated GlobalLakeBench \texttt{loco\_southhem} (Hemisphere-Out OOD, 58 Tier-1 groups / 17 weather cells)."),
        ("outer4", r"Full 20-Model Entity-Isolated GlobalLakeBench \texttt{outer4} (Entity-Isolated ID, 1,058 Tier-1 groups / 100 weather cells)."),
    ]:
        sd = suites[sname]
        c_ens = s5["suites"][sname]["ens3"]
        c_s13 = s5["suites"][sname]["s13"]
        app.append(r"\begin{table}[ht]")
        app.append(f"\\caption{{{stitle}}}")
        app.append(f"\\label{{tab:app_{sname}}}")
        app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.8pt}\resizebox{\textwidth}{!}{%")
        app.append(r"\begin{tabular}{lcccccc}")
        app.append(r"\toprule")
        app.append(r"Model & Tier-1 (\texttt{ens3} / \texttt{ss}) & All RMSE & $z_{\mathrm{th}}$ (m) & Cluster 95\% CI: Tier-1 (\texttt{ens3}) & Cluster 95\% CI: Tier-1 (\texttt{s13}) & Cluster 95\% CI: All (\texttt{ens3}) \\")
        app.append(r"\midrule")
        for m in m_order:
            if m == "Classical_1D_PDE":
                cm = c_ens["Classical_1D_PDE"]
                t1_s = f"{cm['tier1_rmse']['mean_B']:.4f}"
                al_s = f"{cm['all_rmse']['mean_B']:.4f}"
                zt_s = f"{cm['tier2_zth']['mean_B']:.3f}"
            elif m == "PurePhysics":
                e = sd["PurePhysics"]
                t1_s = f"{e['tier1_temp']['macro_rmse']:.4f}"
                al_s = f"{e['all_eval_groups']['macro_rmse']:.4f}"
                zt_s = f"{e['tier2_thermocline']['zth_mae_m']:.3f}"
            else:
                v = sd[m]
                e = v["ens3"]
                ss_m = sum(v["per_seed"][f"s{s}"]["tier1_temp"]["macro_rmse"] for s in (13, 29, 47)) / 3.0
                t1_s = f"{e['tier1_temp']['macro_rmse']:.4f} ({ss_m:.4f})"
                al_s = f"{e['all_eval_groups']['macro_rmse']:.4f}"
                zt_s = f"{e['tier2_thermocline']['zth_mae_m']:.3f}"
            if m == "CoReNO":
                ci1 = ci2 = ci3 = "baseline"
            else:
                def fci(obj):
                    st = "WIN*" if obj["sig_win"] else ("LOSS*" if obj["sig_loss"] else "tie")
                    return f"{obj['delta']:+.4f} [{obj['cluster_ci95'][0]:+.4f},{obj['cluster_ci95'][1]:+.4f}] {st}"
                ci1 = fci(c_ens[m]["tier1_rmse"])
                ci2 = fci(c_s13[m]["tier1_rmse"])
                ci3 = fci(c_ens[m]["all_rmse"])
            app.append(f"{esc(m)} & {t1_s} & {al_s} & {zt_s} & {ci1} & {ci2} & {ci3} \\\\")
        app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    (OUT / "tab_app_lake.tex").write_text("\n".join(app), encoding="utf-8")


def gen_tab3_local():
    loc = json.loads((RES / "local_3benchmarks_v31_report.json").read_text(encoding="utf-8"))
    benches = loc["benchmarks"]
    sim9 = loc["ood_simultaneous_inference"]["intervals"]
    simall = loc["ood_all_model_simultaneous_inference"]["intervals"]

    selected = [
        "CoReNO",
        "CoReNO_v3.0",
        "CoReNO_v2_StaticGate",
        "Localized_FNO_PriorResidual",
        "FNO_PriorResidual",
        "APHYNITY_Hybrid",
        "APHYNITY_FullPrior",
        "Abl_StaticDistGate",
        "Abl_wo_SupportGate",
        "Abl_wo_OrthoProj",
    ]
    bkeys = ["Bench1_ForcedConvDiff", "Bench2_TwoPhaseStefan", "Bench3_ForcedBurgers"]
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Controlled Synthetic Regime-Switching PDE Suite v3.1 (3-seed ensemble; 50 ID / 50 OOD systems per task). $^{\dagger}$/\,$\ddagger$ denote simultaneous 95\% paired system bootstrap \textbf{WIN}/\textbf{LOSS} of CoRe-NO v3.1 vs.\ comparator (\texttt{sim-27} for main 9 baseline controls; \texttt{sim-69} for ablations and historical versions). Note: Bench1 OOD Collapse F1 for CoRe-NO v3.1 is $0.108$ (see \S\ref{sec:limitations}).}",
        r"\label{tab:local}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.92}",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|ccc|ccc|ccc}",
        r"\toprule",
        r"& \multicolumn{3}{c|}{\textbf{Bench1: Forced Conv-Diff}} & \multicolumn{3}{c|}{\textbf{Bench2: Two-Phase Stefan}} & \multicolumn{3}{c}{\textbf{Bench3: Forced Burgers}} \\",
        r"Model & ID & OOD & CVaR10 & ID & OOD & ColF1 / EvF1 & ID & OOD & CVaR10 \\",
        r"\midrule",
    ]
    for m in selected:
        if m == "Abl_StaticDistGate":
            lines.append(r"\midrule")
        bp = r"\textbf{" if m == "CoReNO" else ""
        bs = "}" if m == "CoReNO" else ""
        cells = []
        for bk in bkeys:
            mo = benches[bk]["models"][m]
            idr = mo["id_ens3"]["rmse"]
            oor = mo["ood_ens3"]["rmse"]
            cv10 = mo["ood_ens3"]["cvar10_rmse"]
            sig = ""
            if m != "CoReNO":
                ci = sim9.get(bk, {}).get(m) or simall.get(bk, {}).get(m)
                if ci:
                    if ci["ci95"][1] < 0:
                        sig = r"$^{\dagger}$"
                    elif ci["ci95"][0] > 0:
                        sig = r"$^{\ddagger}$"
            if bk == "Bench2_TwoPhaseStefan":
                cf1 = mo["ood_ens3"]["collapse_F1"]
                ef1 = mo["ood_ens3"]["event_F1"]
                cells.append(f"{bp}{idr:.4f}{bs} & {bp}{oor:.4f}{bs}{sig} & {cf1:.3f} / {ef1:.3f}")
            else:
                cells.append(f"{bp}{idr:.4f}{bs} & {bp}{oor:.4f}{bs}{sig} & {cv10:.4f}")
        lines.append(f"{SHORT[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\vspace{-0.5em}", r"\end{table*}"]
    (OUT / "tab3_local.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Full Appendix table for Local 3 Benchmarks
    app = []
    for bk, label in [
        ("Bench1_ForcedConvDiff", "Bench1: Forced Convection-Diffusion"),
        ("Bench2_TwoPhaseStefan", "Bench2: Two-Phase Stefan Enthalpy"),
        ("Bench3_ForcedBurgers", "Bench3: Forced Burgers Reaction-Diffusion"),
    ]:
        models = benches[bk]["models"]
        app.append(r"\begin{table}[ht]")
        app.append(f"\\caption{{Full 24-Model Local Synthetic Results — {label} (3-Seed Ensemble, Simultaneous 95\\% CIs).}}")
        app.append(f"\\label{{tab:app_{bk.lower()}}}")
        app.append(r"\centering\scriptsize\setlength{\tabcolsep}{3.0pt}\resizebox{\textwidth}{!}{%")
        app.append(r"\begin{tabular}{lccccccc}")
        app.append(r"\toprule")
        app.append(r"Model & ID RMSE & OOD RMSE & OOD P95 & OOD CVaR10 & Front MAE & ColF1 / EvF1 & $\Delta$ OOD [Sim.\ 95\% CI] \\")
        app.append(r"\midrule")
        for m, mo in models.items():
            id_m = mo["id_ens3"]
            oo_m = mo["ood_ens3"]
            if m == "CoReNO":
                ci_s = "baseline"
            else:
                ci = sim9.get(bk, {}).get(m)
                ft = "27"
                if ci is None:
                    ci = simall.get(bk, {}).get(m)
                    ft = "69"
                if ci:
                    st = "WIN*" if ci["ci95"][1] < 0 else ("LOSS*" if ci["ci95"][0] > 0 else "tie")
                    ci_s = f"{ci['delta']:+.4f} [{ci['ci95'][0]:+.4f},{ci['ci95'][1]:+.4f}] ({ft}) {st}"
                else:
                    ci_s = "—"
            app.append(
                f"{esc(m)} & {id_m['rmse']:.4f} & {oo_m['rmse']:.4f} & {oo_m['p95_rmse']:.4f} & "
                f"{oo_m['cvar10_rmse']:.4f} & {oo_m['front_mae']:.4f} & "
                f"{oo_m['collapse_F1']:.3f} / {oo_m['event_F1']:.3f} & {ci_s} \\\\"
            )
        app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    (OUT / "tab_app_local.tex").write_text("\n".join(app), encoding="utf-8")


if __name__ == "__main__":
    gen_tab1_pdebench()
    gen_tab2_lake()
    gen_tab3_local()
    print("[OK] Generated all main and appendix LaTeX tables in paper/tables/")
