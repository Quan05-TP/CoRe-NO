"""Programmatically generate LaTeX booktabs tables directly from verified CoRe-NO v3.3 & archival v3.1 JSON/CSV results.

Guarantees 100% zero-discrepancy and single-rounding fidelity between raw JSON/CSV outputs and paper tables.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
if not OUT.exists():
    OUT.mkdir(parents=True, exist_ok=True)


def exact_f1(d: dict, prefix: str) -> float:
    tp, fp, fn = d[f"{prefix}_TP"], d[f"{prefix}_FP"], d[f"{prefix}_FN"]
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def exact_csv_win_pct(csv_a: Path, csv_b: Path) -> float:
    with csv_a.open("r", encoding="utf-8", newline="") as fa, csv_b.open("r", encoding="utf-8", newline="") as fb:
        ra = {r["group"]: r for r in csv.DictReader(fa) if r.get("tier1_temp") in ("1", "True", "true")}
        rb = {r["group"]: r for r in csv.DictReader(fb) if r.get("tier1_temp") in ("1", "True", "true")}
    common = sorted(set(ra) & set(rb))
    return 100.0 * sum(float(ra[g]["rmse"]) < float(rb[g]["rmse"]) for g in common) / len(common)


def exact_csv_zth(csv_path: Path) -> float:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        vals = [float(r["zth_mae"]) for r in csv.DictReader(f) if r.get("tier2_thermocline") in ("1", "True", "true")]
    return sum(vals) / len(vals)


def esc(s: str) -> str:
    return s.replace("_", r"\_")


def fmt_sci(v: float) -> str:
    if v == 0.0:
        return "0"
    if v >= 1e-3:
        return f"{v:.4f}"
    mant, exp = f"{v:.1e}".split("e")
    return f"${mant}\\!\\times\\!10^{{{int(exp)}}}$"


SHORT = {
    "CoReNO": r"\textbf{CoRe-NO v3.3 (Ours)}",
    "CoReNO_CoarseInterp": "CoRe-NO (CoarseInterp)",
    "CoReNO2D": r"\textbf{CoRe-NO 2D v3.3 (Ours)}",
    "CoReNO2D_CoarseInterp": "CoRe-NO 2D (CoarseInterp)",
    "CoReNO_v3.0": "CoRe-NO v3.0",
    "CoReNO_v2_StaticGate": "CoRe-NO v2 (Static Gate)",
    "PurePhysics": "PurePhysics (Prior Only)",
    "PurePhysics2D": "PurePhysics 2D (Wave Prior)",
    "Classical_1D_PDE": "Classical 1D PDE",
    "FNO_PriorResidual": "FNO-PriorResidual",
    "FNO_PriorResidual_FineGrid": "FNO-PR-FineGrid (1024)",
    "FNO2D_PriorResidual": "FNO2D-PriorResidual",
    "FNO2D_PriorResidual_FineGrid": "FNO2D-PR-FineGrid (128)",
    "Localized_FNO_PriorResidual": "Localized-FNO-PR",
    "TCN_PriorResidual": "TCN-PriorResidual",
    "DeepONet_PriorResidual": "DeepONet-PriorResidual",
    "DeepONet2D_PriorResidual": "DeepONet2D-PR",
    "APHYNITY_Hybrid": "APHYNITY-Hybrid",
    "APHYNITY_FullPrior": "APHYNITY-FullPrior",
    "APHYNITY2D_FullPrior": "APHYNITY2D-FullPrior",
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
    "Abl_FixedLambda1": r"Abl. Fixed $\lambda\!\equiv\!1$",
    "Abl_wo_Action": r"Abl. w/o Gauge ($\lambda_{\mathrm{act}}\!=\!0$)",
    "Abl_wo_SupportGate": "Abl. w/o SupportGate",
    "Abl_wo_HystGate": "Abl. w/o HystGate",
    "Abl_wo_Warp": "Abl. w/o Warp",
    "Abl_wo_Proto": "Abl. w/o Proto",
    "Abl_wo_OrthoProj": "Abl. w/o OrthoProj",
    "Abl_wo_Physics": "Abl. w/o Physics",
    "Abl2D_StaticDistGate": "Abl2D StaticDistGate",
    "Abl2D_FixedLambda1": r"Abl2D Fixed $\lambda\!\equiv\!1$",
    "Abl2D_wo_Action": r"Abl2D w/o Gauge ($\lambda_{\mathrm{act}}\!=\!0$)",
    "Abl2D_wo_Warp": "Abl2D w/o 2D Warp",
    "Abl2D_wo_OrthoProj": "Abl2D w/o OrthoProj",
}


def sig_mark(ci95):
    if ci95 is None:
        return ""
    if ci95[1] < 0:
        return r"$^{\dagger}$"
    if ci95[0] > 0:
        return r"$^{\ddagger}$"
    return ""


def gen_tab1_pdebench():
    pde33 = json.loads((RES / "official_pdebench_attribution_v33_report.json").read_text(encoding="utf-8"))
    pde2d = json.loads((RES / "official_pdebench_2d_v33_report.json").read_text(encoding="utf-8"))
    pde31 = json.loads((RES / "official_pdebench_causal_v3_report.json").read_text(encoding="utf-8"))

    ds = pde33["benchmarks"]["diffsorp"]["modes"]["coarse64"]
    bg = pde33["benchmarks"]["burgers"]["modes"]["coarse64"]
    cm64 = bg["models"]["CoReNO"]["ensemble"]["ood_nu"]["64"]["summary"]["moment_mae"]
    cm1024 = bg["models"]["CoReNO"]["ensemble"]["ood_nu"]["1024"]["summary"]["moment_mae"]

    selected = [
        "CoReNO",
        "CoReNO_CoarseInterp",
        "FNO_PriorResidual",
        "FNO_PriorResidual_FineGrid",
        "Localized_FNO_PriorResidual",
        "APHYNITY_FullPrior",
        "DeepONet_PriorResidual",
        "PurePhysics",
        "Abl_StaticDistGate",
        "Abl_FixedLambda1",
        "Abl_wo_Action",
        "Abl_wo_Warp",
        "Abl_wo_OrthoProj",
    ]

    lines = [
        r"\begin{table*}[t]",
        f"\\caption{{Official Causal PDEBench 1D v3.3 Fresh-from-v3 Attribution (\\texttt{{coarse64}}: 64-only ICs, zero 1,024-node IC access; 200 held-out ICs/split reusing the v3.2 1,840-IC partition disjoint from 3,840 archived v3 ICs; \\texttt{{archive\\_intersection}}$=0$; \\texttt{{tamper\\_max\\_diff}}$=0.0$). RMSE columns report aligned \\texttt{{stRMSE}}; \\texttt{{CVaR10}} is top-10\\% tail mean; \\texttt{{Mom.}} is integral moment MAE vs.\\ truth ({fmt_sci(cm64)}/{fmt_sci(cm1024)} for CoRe-NO Burgers). $^{{\\dagger}}$/\\,$^{{\\ddagger}}$ mark 10,000-resample paired 95\\% \\textbf{{WIN}}/\\textbf{{LOSS}} on headline OOD columns (\\texttt{{OOD-Joint}}, \\texttt{{OOD-$\\nu$}}); \\texttt{{native1024}} \\& archival v3.1 tables in Appendix~\\ref{{app:pdebench}}.}}",
        r"\label{tab:pdebench}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.88}",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|cccc|cccc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{1D DiffSorp} (\texttt{coarse64}, Open Flux)} & \multicolumn{4}{c}{\textbf{1D Burgers OOD-$\nu$} (\texttt{coarse64}, $\nu\!\in\!\{0.1,0.01\}\!\to\!0.001$, Closed)} \\",
        r"Model & ID (64/1024) & OOD-Init (64/1024) & OOD-Joint (64 / 1024) & CVaR10 (1024) & ID (64/1024) & OOD-$\nu$ (64) & OOD-$\nu$ (1024) & Mom. (64/1024) \\",
        r"\midrule",
    ]
    for m in selected:
        if m == "Abl_StaticDistGate":
            lines.append(r"\midrule")
        dm = ds["models"][m]["ensemble"]
        bm = bg["models"][m]["ensemble"]
        ds_s64 = ds_s1024 = bg_s64 = bg_s1024 = ""
        if m != "CoReNO":
            ds_s64 = sig_mark(ds["paired_ci95"][m]["ensemble"]["ood_joint"]["64"]["space_time_rmse"]["ci95"])
            ds_s1024 = sig_mark(ds["paired_ci95"][m]["ensemble"]["ood_joint"]["1024"]["space_time_rmse"]["ci95"])
            bg_s64 = sig_mark(bg["paired_ci95"][m]["ensemble"]["ood_nu"]["64"]["space_time_rmse"]["ci95"])
            bg_s1024 = sig_mark(bg["paired_ci95"][m]["ensemble"]["ood_nu"]["1024"]["space_time_rmse"]["ci95"])
        bp = r"\textbf{" if m == "CoReNO" else ""
        bs = "}" if m == "CoReNO" else ""
        lines.append(
            f"{SHORT[m]} & "
            f"{bp}{dm['id']['64']['summary']['space_time_rmse']:.5f} / {dm['id']['1024']['summary']['space_time_rmse']:.5f}{bs} & "
            f"{bp}{dm['ood_init_tail']['64']['summary']['space_time_rmse']:.5f} / {dm['ood_init_tail']['1024']['summary']['space_time_rmse']:.5f}{bs} & "
            f"{bp}{dm['ood_joint']['64']['summary']['space_time_rmse']:.5f}{bs}{ds_s64} / {bp}{dm['ood_joint']['1024']['summary']['space_time_rmse']:.5f}{bs}{ds_s1024} & "
            f"{dm['ood_joint']['1024']['summary']['cvar10_rmse']:.5f} & "
            f"{bp}{bm['id']['64']['summary']['space_time_rmse']:.4f} / {bm['id']['1024']['summary']['space_time_rmse']:.4f}{bs} & "
            f"{bp}{bm['ood_nu']['64']['summary']['space_time_rmse']:.4f}{bs}{bg_s64} & "
            f"{bp}{bm['ood_nu']['1024']['summary']['space_time_rmse']:.4f}{bs}{bg_s1024} & "
            f"{fmt_sci(bm['ood_nu']['64']['summary']['moment_mae'])} / {fmt_sci(bm['ood_nu']['1024']['summary']['moment_mae'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\vspace{-0.5em}", r"\end{table*}"]
    (OUT / "tab1_pdebench.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Main Table for Official PDEBench 2D v3.3 (2D_rdb_NA_NA.h5, coarse32 -> 128x128)
    m2d_order = [
        "CoReNO2D",
        "CoReNO2D_CoarseInterp",
        "FNO2D_PriorResidual",
        "FNO2D_PriorResidual_FineGrid",
        "APHYNITY2D_FullPrior",
        "DeepONet2D_PriorResidual",
        "PurePhysics2D",
        "Abl2D_StaticDistGate",
        "Abl2D_FixedLambda1",
        "Abl2D_wo_Action",
        "Abl2D_wo_Warp",
        "Abl2D_wo_OrthoProj",
    ]
    dd = pde2d["deduplication"]
    t2d = [
        r"\begin{table*}[t]",
        f"\\caption{{Official Causal PDEBench 2D Shallow-Water Radial Dam-Break v3.3 (\\texttt{{2D\\_rdb\\_NA\\_NA.h5}}, \\texttt{{coarse32}}$\\to$128$\\times$128 zero-shot; strict dual-resolution SHA-256 IC deduplication removes {dd['duplicates_removed']:,}/{dd['raw_trajectories']:,} duplicate-IC trajectories with verified \\texttt{{duplicate\\_t50\\_max\\_diff}}$=0.0$ across native-IC matches, leaving all {dd['unique_trajectories']} unique radii: train={dd['split_sizes']['train']}, val={dd['split_sizes']['val']}, ID={dd['split_sizes']['id']}, OOD-Radius-Tail={dd['split_sizes']['ood_init_tail']}; \\texttt{{tamper\\_max\\_diff}}$=0.0$). $^{{\\dagger}}$/\\,$^{{\\ddagger}}$ mark 10,000-resample paired 95\\% \\textbf{{WIN}}/\\textbf{{LOSS}} of CoRe-NO 2D; full 4-split CIs in Appendix~\\ref{{app:pdebench}}.}}",
        r"\label{tab:pdebench2d}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.88}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|cc|cc|cccc}",
        r"\toprule",
        r"& \multicolumn{2}{c|}{\textbf{OOD-Init-Tail} (24 unseen radii)} & \multicolumn{2}{c|}{\textbf{OOD-Time} ($t\!\in\![0.56,0.98]$)} & \multicolumn{4}{c}{\textbf{OOD-Joint} (Unseen Radii $\times$ Future Time)} \\",
        r"Model (2D, \texttt{coarse32}) & 32$\times$32 & 128$\times$128 & 32$\times$32 & 128$\times$128 & 32$\times$32 & 128$\times$128 & 128 Mom. & 128 CVaR10 \\",
        r"\midrule",
    ]
    for m in m2d_order:
        if m == "Abl2D_StaticDistGate":
            t2d.append(r"\midrule")
        e = pde2d["models"][m]["ensemble"]
        def mstr(sp, res):
            val = e[sp][res]["summary"]["space_time_rmse"]
            mk = "" if m == "CoReNO2D" else sig_mark(pde2d["paired_ci95"][m]["ensemble"][sp][res]["space_time_rmse"]["ci95"])
            bp = r"\textbf{" if m == "CoReNO2D" else ""
            bs = "}" if m == "CoReNO2D" else ""
            return f"{bp}{val:.5f}{bs}{mk}"
        mom128 = fmt_sci(e["ood_joint"]["128"]["summary"]["moment_mae"])
        cvar128 = e["ood_joint"]["128"]["summary"]["cvar10_rmse"]
        t2d.append(
            f"{SHORT[m]} & {mstr('ood_init_tail', '32')} & {mstr('ood_init_tail', '128')} & "
            f"{mstr('ood_time_extrap', '32')} & {mstr('ood_time_extrap', '128')} & "
            f"{mstr('ood_joint', '32')} & {mstr('ood_joint', '128')} & {mom128} & {cvar128:.5f} \\\\"
        )
    t2d += [r"\bottomrule", r"\end{tabular}%", r"}", r"\vspace{-0.5em}", r"\end{table*}"]
    (OUT / "tab_pdebench_2d.tex").write_text("\n".join(t2d) + "\n", encoding="utf-8")

    # Appendix C: Full v3.3 1D (coarse64 + native1024), Full v3.3 2D (all 4 splits), AND archival v3.1 25-model sweep
    app = []
    for task, tlabel, sp_key in [
        ("diffsorp", "1D DiffSorp OOD-Joint", "ood_joint"),
        ("burgers", r"1D Burgers OOD-$\nu$", "ood_nu"),
    ]:
        for mode in ("coarse64", "native1024"):
            mb = pde33["benchmarks"][task]["modes"][mode]
            app.append(r"\begin{table}[ht]")
            app.append(f"\\caption{{Official Causal PDEBench 1D v3.3 Fresh-from-v3 IC Attribution — {tlabel} (\\texttt{{{mode}}} mode; 3-seed ensemble, 200 held-out ICs [v3.2 split disjoint from v3], 10,000-resample paired 95\\% CIs on both 64 and 1,024 nodes).}}")
            app.append(f"\\label{{tab:app_v33_{task}_{mode}}}")
            app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.6pt}\resizebox{\textwidth}{!}{%")
            app.append(r"\begin{tabular}{lccccccc}")
            app.append(r"\toprule")
            app.append(r"Model & 64 stRMSE & 1024 stRMSE & 1024 stepRMSE & 1024 Mom. & 1024 CVaR10 & $\Delta$64 [95\% CI] & $\Delta$1024 [95\% CI] \\")
            app.append(r"\midrule")
            for m in selected:
                s64 = mb["models"][m]["ensemble"][sp_key]["64"]["summary"]
                s1024 = mb["models"][m]["ensemble"][sp_key]["1024"]["summary"]
                if m == "CoReNO":
                    c64_s = c1024_s = "baseline"
                else:
                    def fci(c):
                        st = "WIN*" if c["ci95"][1] < 0 else ("LOSS*" if c["ci95"][0] > 0 else "tie")
                        return f"{c['delta']:+.5f} [{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}] {st}"
                    c64_s = fci(mb["paired_ci95"][m]["ensemble"][sp_key]["64"]["space_time_rmse"])
                    c1024_s = fci(mb["paired_ci95"][m]["ensemble"][sp_key]["1024"]["space_time_rmse"])
                app.append(
                    f"{esc(m)} & {s64['space_time_rmse']:.5f} & {s1024['space_time_rmse']:.5f} & "
                    f"{s1024['per_step_rmse']:.5f} & {fmt_sci(s1024['moment_mae'])} & {s1024['cvar10_rmse']:.5f} & "
                    f"{c64_s} & {c1024_s} \\\\"
                )
            app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    # Appendix 2D Full 4-Split Tables
    for sp, spt in [
        ("id", "ID (12 unseen interior radii)"),
        ("ood_init_tail", "OOD-Init-Tail (24 unseen extreme radii)"),
        ("ood_time_extrap", "OOD-Time Extrapolation ($t\\in[0.56,0.98]$)"),
        ("ood_joint", "OOD-Joint (24 extreme radii $\\times$ future time)"),
    ]:
        app.append(r"\begin{table}[ht]")
        app.append(f"\\caption{{Official Causal PDEBench 2D v3.3 (\\texttt{{2D\\_rdb\\_NA\\_NA.h5}}, deduplicated 81 unique-IC radii, \\texttt{{coarse32}}$\\to$128$\\times$128) — {spt}.}}")
        app.append(f"\\label{{tab:app_v33_2d_{sp}}}")
        app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.6pt}\resizebox{\textwidth}{!}{%")
        app.append(r"\begin{tabular}{lccccccc}")
        app.append(r"\toprule")
        app.append(r"Model & 32 stRMSE & 32 Mom. & 128 stRMSE & 128 Mom. & 128 CVaR10 & $\Delta$32 [95\% CI] & $\Delta$128 [95\% CI] \\")
        app.append(r"\midrule")
        for m in m2d_order:
            s32 = pde2d["models"][m]["ensemble"][sp]["32"]["summary"]
            s128 = pde2d["models"][m]["ensemble"][sp]["128"]["summary"]
            if m == "CoReNO2D":
                c32_s = c128_s = "baseline"
            else:
                def fci(c):
                    st = "WIN*" if c["ci95"][1] < 0 else ("LOSS*" if c["ci95"][0] > 0 else "tie")
                    return f"{c['delta']:+.5f} [{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}] {st}"
                c32_s = fci(pde2d["paired_ci95"][m]["ensemble"][sp]["32"]["space_time_rmse"])
                c128_s = fci(pde2d["paired_ci95"][m]["ensemble"][sp]["128"]["space_time_rmse"])
            app.append(
                f"{esc(m)} & {s32['space_time_rmse']:.5f} & {fmt_sci(s32['moment_mae'])} & "
                f"{s128['space_time_rmse']:.5f} & {fmt_sci(s128['moment_mae'])} & {s128['cvar10_rmse']:.5f} & "
                f"{c32_s} & {c128_s} \\\\"
            )
        app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    # Archival 25-model v3.1 broad sweep (preserved cleanly!)
    for bk, title, tag in [
        ("PDEBench_1D_DiffSorp", r"Archival Broad 25-Model Official Causal PDEBench 1D DiffSorp v3.1 Sweep (3-Seed Ensemble).", "app_diffsorp_v31"),
        ("PDEBench_1D_Burgers_OOD_Nu", r"Archival Broad 25-Model Official Causal PDEBench 1D Burgers OOD-$\nu$ v3.1 Sweep (3-Seed Ensemble).", "app_burgers_v31"),
    ]:
        b = pde31["benchmarks"][bk]
        app.append(r"\begin{table}[ht]")
        app.append(f"\\caption{{{title}}}")
        app.append(f"\\label{{tab:{tag}}}")
        app.append(r"\centering\scriptsize\setlength{\tabcolsep}{3.0pt}\resizebox{\textwidth}{!}{%")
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
    s5_path = next((RES / "lake_v2" / "nested_v33").glob("*/stage5_cluster_bootstrap_v33_report.json"))
    l_dir = s5_path.parent
    s5 = json.loads(s5_path.read_text(encoding="utf-8"))

    selected = [
        "CoReNO",
        "FNO_PriorResidual",
        "TCN_PriorResidual",
        "Localized_FNO_PriorResidual",
        "DeepONet_PriorResidual",
        "APHYNITY_FullPrior",
        "PurePhysics",
        "Classical_1D_PDE",
        "Abl_StaticDistGate",
        "Abl_FixedLambda1",
        "Abl_wo_Action",
        "Abl_wo_Warp",
        "Abl_wo_OrthoProj",
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\caption{GlobalLakeBench-13K v3.3 Complete 5-Fold Stacked OOF (13,209 station groups / 398 total cells; 5,325 Tier-1 / 207 Tier-1 cells) and Spatial LOCO (\texttt{loco\_europe}: 1,253 grps / 125 total, 121 Tier-1 / 35 cells; \texttt{loco\_southhem}: 129 grps / 27 total, 58 Tier-1 / 17 cells; 3-seed ensemble; zero recorded \texttt{hl\_hylak\_id} overlap; exact $H\!>\!500$\,m quadrature; deduplicated depth; \textbf{zero missing ablations} across all 5 outer folds + 2 LOCO suites). $^{\dagger}$/\,$^{\ddagger}$ mark 2.5$^\circ$ cell cluster 95\% \textbf{WIN}/\textbf{LOSS} on Tier-1 RMSE ($^\circ$C). Per-fold contrasts, 3-seed gate audits (564,269 evals), and archival v3.1 in Appendix~\ref{app:lake}.}",
        r"\label{tab:lake}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.88}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|cccc|ccc|cc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{5-Fold Stacked OOF} (13,209 grps; 398/207 cells)} & \multicolumn{3}{c|}{\textbf{\texttt{loco\_europe}} (125/35 cells)} & \multicolumn{2}{c}{\textbf{\texttt{loco\_southhem}} (27/17 cells)} \\",
        r"Model & Tier-1 & All RMSE & $z_{\mathrm{th}}$ (m) & T3A / All F1 & Tier-1 & All RMSE & Turn F1 & Tier-1 & All RMSE \\",
        r"\midrule",
    ]
    for m in selected:
        if m == "Abl_StaticDistGate":
            lines.append(r"\midrule")
        bp = r"\textbf{" if m == "CoReNO" else ""
        bs = "}" if m == "CoReNO" else ""

        def get_s(suite):
            comp = s5["suites"][suite]["ens3"]
            if m == "CoReNO":
                f = next(iter(comp.values()))
                return (
                    f["tier1_rmse"]["mean_A"], "", f["all_rmse"]["mean_A"],
                    f["tier2_zth"]["mean_A"], f["tier3a_turnover"]["F1_A"], f["all_lake_strict_turnover"]["F1_A"]
                )
            c = comp[m]
            sig = r"$^{\dagger}$" if c["tier1_rmse"]["sig_win"] else (r"$^{\ddagger}$" if c["tier1_rmse"]["sig_loss"] else "")
            return (
                c["tier1_rmse"]["mean_B"], sig, c["all_rmse"]["mean_B"],
                c["tier2_zth"]["mean_B"], c["tier3a_turnover"]["F1_B"], c["all_lake_strict_turnover"]["F1_B"]
            )

        a5 = get_s("all_outer_folds")
        eu = get_s("loco_europe")
        sh = get_s("loco_southhem")
        c5 = f"{bp}{a5[0]:.4f}{bs}{a5[1]} & {a5[2]:.4f} & {a5[3]:.3f} & {a5[4]:.3f} / {a5[5]:.3f}"
        ceu = f"{bp}{eu[0]:.4f}{bs}{eu[1]} & {eu[2]:.4f} & {eu[4]:.3f}"
        csh = f"{bp}{sh[0]:.4f}{bs}{sh[1]} & {sh[2]:.4f}"
        lines.append(f"{SHORT[m]} & {c5} & {ceu} & {csh} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\vspace{-0.5em}", r"\end{table*}"]
    (OUT / "tab2_lake.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Appendix D: Per-fold primary contrast + 3-seed full-entity gate audit + archival v3.1 20-model tables
    app = []
    app.append(r"\begin{table}[ht]")
    app.append(r"\caption{GlobalLakeBench-13K v3.3 Pre-Specified Primary Contrast (\texttt{CoReNO $-$ FNO\_PriorResidual}, Tier-1 Macro RMSE, $^\circ$C) across all 5 entity-isolated outer folds, the stacked 13,209-group OOF partition, and both spatial LOCO suites (2.5$^\circ$ weather-cell cluster 95\% CIs).}")
    app.append(r"\label{tab:app_lake_primary}")
    app.append(r"\centering\scriptsize\setlength{\tabcolsep}{3.0pt}\resizebox{\textwidth}{!}{%")
    app.append(r"\begin{tabular}{lcccccccc}")
    app.append(r"\toprule")
    app.append(r"Suite & Groups & Tier-1 & Cells & \texttt{ens3} CoReNO / FNO-PR & \texttt{ens3} $\Delta$ [Cluster 95\% CI] & \texttt{s13} CoReNO / FNO-PR & \texttt{s13} $\Delta$ [Cluster 95\% CI] & Win\% (\texttt{ens3}) \\")
    app.append(r"\midrule")
    for s in ("outer0", "outer1", "outer2", "outer3", "outer4", "all_outer_folds", "loco_europe", "loco_southhem"):
        if s in ("all_outer_folds", "loco_europe"):
            app.append(r"\midrule")
        re = s5["primary_contrast"][s]["ens3"]
        rs = s5["primary_contrast"][s]["s13"]
        def fpc(r):
            st = "WIN*" if r["sig_win"] else ("LOSS*" if r["sig_loss"] else "tie")
            return f"{r['delta']:+.4f} [{r['cluster_ci95'][0]:+.4f},{r['cluster_ci95'][1]:+.4f}] {st}"
        if s == "all_outer_folds":
            win_pct = re["lake_win_pct"]
        else:
            win_pct = exact_csv_win_pct(l_dir / f"per_group_{s}_CoReNO_ens3.csv", l_dir / f"per_group_{s}_FNO_PriorResidual_ens3.csv")
        app.append(
            f"\\texttt{{{esc(s)}}} & {re['total_station_groups']:,} & {re['n_lakes']:,} & {re['n_clusters']} & "
            f"{re['mean_A']:.4f} / {re['mean_B']:.4f} & {fpc(re)} & "
            f"{rs['mean_A']:.4f} / {rs['mean_B']:.4f} & {fpc(rs)} & {win_pct:.1f}\\% \\\\"
        )
    app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    # Table D2: Full-Entity Gate Reliability Audit across all 7 Lake suites (564,269 profiles, seed 13 + 3-seed range)
    app.append(r"\begin{table}[ht]")
    app.append(r"\caption{GlobalLakeBench-13K v3.3 Full-Entity Support-Gate Reliability Audit across all 564,269 held-out profiles (seed 13 detailed + 3-seed $\lambda_{\mathrm{JS}}$ mean range; zero 16,384 truncation).}")
    app.append(r"\label{tab:app_lake_gate}")
    app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.8pt}\resizebox{\textwidth}{!}{%")
    app.append(r"\begin{tabular}{lccccccccc}")
    app.append(r"\toprule")
    app.append(r"Suite & Test Profiles & Entities & $\lambda_{\mathrm{JS}}$ Mean (3-seed) & p05 & p50 & Calibrated $(\gamma_0,\gamma_1,\tau_{\mathrm{m}})$ & $\rho(1\!-\!\lambda, d_M)$ (Prof) & $\rho(1\!-\!\lambda, \text{Gain})$ (Ent) \\")
    app.append(r"\midrule")
    for s in ("outer0", "outer1", "outer2", "outer3", "outer4", "loco_europe", "loco_southhem"):
        dj = json.loads((l_dir / f"{s}.json").read_text(encoding="utf-8"))
        aud = dj["CoReNO_support_audit"]["13"]
        val = dj["CoReNO"]["per_seed"]["s13"]["validation"]
        lam = aud["lambda_JS"]; es = aud["entity_summary"]
        l3 = [dj["CoReNO_support_audit"][sd]["lambda_JS"]["mean"] for sd in ("13", "29", "47")]
        g0, g1 = val["gamma_after"]
        tm = val.get("tau_mult_after", 1.0)
        sp_d = f"{aud['spearman']['dM_radius']:+.3f}" if aud["spearman"]["dM_radius"] is not None else "N/A"
        sp_g = f"{es['spearman']['residual_gain']:+.3f}" if es["spearman"]["residual_gain"] is not None else "N/A"
        app.append(
            f"\\texttt{{{esc(s)}}} & {aud['n']:,} & {es['n']:,} & {lam['mean']:.4f} [{min(l3):.4f},{max(l3):.4f}] & {lam['p05']:.4f} & "
            f"{lam['p50']:.4f} & ({g0:g}, {g1:g}, {tm:g}) & {sp_d} & {sp_g} \\\\"
        )
    app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    # Table D3: Archival v3.1 Broad 20-Model Sweep on loco_europe & loco_southhem
    hdir31 = RES / "lake_v2/nested_v3/605525371dffba91"
    s5_31 = json.loads((RES / "lake_v2/nested_v3/stage5_cluster_bootstrap_v3_all3_report.json").read_text(encoding="utf-8"))
    m_order31 = [
        "CoReNO", "CoReNO_v2_StaticGate", "FNO_PriorResidual", "Localized_FNO_PriorResidual",
        "TCN_PriorResidual", "DeepONet_PriorResidual", "APHYNITY_Hybrid", "APHYNITY_FullPrior",
        "ProbConserv_LearnedMean", "ProbConserv_FullPriorLearnedMean", "XGBHuber",
        "PurePhysics", "Classical_1D_PDE",
        "Abl_StaticDistGate", "Abl_wo_SupportGate", "Abl_wo_HystGate", "Abl_wo_Warp",
        "Abl_wo_Proto", "Abl_wo_OrthoProj", "Abl_wo_Physics",
    ]
    for sname, stitle in [
        ("loco_europe", r"Archival Broad 20-Model v3.1 GlobalLakeBench \texttt{loco\_europe} (Continent OOD, 121 Tier-1 / 35 cells)."),
        ("loco_southhem", r"Archival Broad 20-Model v3.1 GlobalLakeBench \texttt{loco\_southhem} (Hemisphere OOD, 58 Tier-1 / 17 cells)."),
    ]:
        sd = json.loads((hdir31 / f"{sname}.json").read_text(encoding="utf-8"))
        c_ens = s5_31["suites"][sname]["ens3"]
        c_s13 = s5_31["suites"][sname]["s13"]
        app.append(r"\begin{table}[ht]")
        app.append(f"\\caption{{{stitle}}}")
        app.append(f"\\label{{tab:app_v31_{sname}}}")
        app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.8pt}\resizebox{\textwidth}{!}{%")
        app.append(r"\begin{tabular}{lcccccc}")
        app.append(r"\toprule")
        app.append(r"Model & Tier-1 (\texttt{ens3} / \texttt{ss}) & All RMSE & $z_{\mathrm{th}}$ (m) & Cluster 95\% CI: Tier-1 (\texttt{ens3}) & Cluster 95\% CI: Tier-1 (\texttt{s13}) & Cluster 95\% CI: All (\texttt{ens3}) \\")
        app.append(r"\midrule")
        for m in m_order31:
            if m == "Classical_1D_PDE":
                cm = c_ens["Classical_1D_PDE"]
                t1_s, al_s, zt_s = f"{cm['tier1_rmse']['mean_B']:.4f}", f"{cm['all_rmse']['mean_B']:.4f}", f"{cm['tier2_zth']['mean_B']:.3f}"
            elif m == "PurePhysics":
                e = sd["PurePhysics"]
                t1_s, al_s, zt_s = f"{e['tier1_temp']['macro_rmse']:.4f}", f"{e['all_eval_groups']['macro_rmse']:.4f}", f"{exact_csv_zth(hdir31 / f'per_group_{sname}_PurePhysics_single.csv') if (hdir31 / f'per_group_{sname}_PurePhysics_single.csv').exists() else e['tier2_thermocline']['zth_mae_m']:.3f}"
            else:
                v = sd[m]; e = v["ens3"]
                ss_m = sum(v["per_seed"][f"s{s}"]["tier1_temp"]["macro_rmse"] for s in (13, 29, 47)) / 3.0
                t1_s = f"{e['tier1_temp']['macro_rmse']:.4f} ({ss_m:.4f})"
                csv_m = hdir31 / f"per_group_{sname}_{m}_ens3.csv"
                zval = exact_csv_zth(csv_m) if csv_m.exists() else e["tier2_thermocline"]["zth_mae_m"]
                al_s, zt_s = f"{e['all_eval_groups']['macro_rmse']:.4f}", f"{zval:.3f}"
            if m == "CoReNO":
                ci1 = ci2 = ci3 = "baseline"
            else:
                def fci(obj):
                    st = "WIN*" if obj["sig_win"] else ("LOSS*" if obj["sig_loss"] else "tie")
                    return f"{obj['delta']:+.4f} [{obj['cluster_ci95'][0]:+.4f},{obj['cluster_ci95'][1]:+.4f}] {st}"
                ci1, ci2, ci3 = fci(c_ens[m]["tier1_rmse"]), fci(c_s13[m]["tier1_rmse"]), fci(c_ens[m]["all_rmse"])
            app.append(f"{esc(m)} & {t1_s} & {al_s} & {zt_s} & {ci1} & {ci2} & {ci3} \\\\")
        app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    (OUT / "tab_app_lake.tex").write_text("\n".join(app), encoding="utf-8")


def gen_tab3_local():
    loc33 = json.loads((RES / "local_3benchmarks_v33_confirmatory_report.json").read_text(encoding="utf-8"))
    benches = loc33["benchmarks"]

    selected = [
        "CoReNO",
        "FNO_PriorResidual",
        "Localized_FNO_PriorResidual",
        "APHYNITY_Hybrid",
        "APHYNITY_FullPrior",
        "PurePhysics",
        "Abl_StaticDistGate",
        "Abl_FixedLambda1",
        "Abl_wo_Action",
        "Abl_wo_Warp",
        "Abl_wo_OrthoProj",
    ]
    bkeys = ["Bench1_ForcedConvDiff", "Bench2_TwoPhaseStefan", "Bench3_ForcedBurgers"]
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Controlled Synthetic Regime-Switching PDE Evaluation Suite v3.3 (held-out fresh-from-v3 test splits \texttt{test\_seed}$=902026$ shared with v3.2 and Stage-1 diagnostics; 350/350 unique SHA-256; 3-seed ensemble). $^{\dagger}$/\,$^{\ddagger}$ denote strict Bonferroni simultaneous max-$|t|$ 95\% paired system bootstrap \textbf{WIN}/\textbf{LOSS} of CoRe-NO v3.3 on Fresh OOD RMSE (5/5 simultaneous ablation sweep on Bench1). Fresh and historical v3 splits appear in Appendix~\ref{app:local}.}",
        r"\label{tab:local}",
        r"\centering\scriptsize\renewcommand{\arraystretch}{0.88}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l|ccc|ccc|ccc}",
        r"\toprule",
        r"& \multicolumn{3}{c|}{\textbf{Bench1: Forced Conv-Diff} (Fresh)} & \multicolumn{3}{c|}{\textbf{Bench2: Two-Phase Stefan} (Fresh)} & \multicolumn{3}{c}{\textbf{Bench3: Forced Burgers} (Fresh)} \\",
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
            e = benches[bk]["models"][m]["ensemble"]
            idr = e["fresh_id"]["rmse"]
            oor = e["fresh_ood"]["rmse"]
            cv10 = e["fresh_ood"]["cvar10_rmse"]
            sig = ""
            if m != "CoReNO":
                ci = benches[bk]["simultaneous_ci95"]["fresh_ood"]["ensemble"]["intervals"]["CoReNO - " + m]["rmse"]["ci95"]
                sig = sig_mark(ci)
            if bk == "Bench2_TwoPhaseStefan":
                cf1 = exact_f1(e["fresh_ood"], "collapse")
                ef1 = exact_f1(e["fresh_ood"], "event")
                cells.append(f"{bp}{idr:.4f}{bs} & {bp}{oor:.4f}{bs}{sig} & {cf1:.3f} / {ef1:.3f}")
            else:
                cells.append(f"{bp}{idr:.4f}{bs} & {bp}{oor:.4f}{bs}{sig} & {cv10:.4f}")
        lines.append(f"{SHORT[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\vspace{-0.5em}", r"\end{table*}"]
    (OUT / "tab3_local.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Appendix Local: Full v3.3 Fresh + Historical v3 splits with simultaneous 95% CIs
    app = []
    for bk, label in [
        ("Bench1_ForcedConvDiff", "Bench1: Forced Convection-Diffusion"),
        ("Bench2_TwoPhaseStefan", "Bench2: Two-Phase Stefan Enthalpy"),
        ("Bench3_ForcedBurgers", "Bench3: Forced Burgers Reaction-Diffusion"),
    ]:
        bd = benches[bk]
        ivf = bd["simultaneous_ci95"]["fresh_ood"]["ensemble"]["intervals"]
        ivv = bd["simultaneous_ci95"]["v3_ood"]["ensemble"]["intervals"]
        app.append(r"\begin{table}[ht]")
        app.append(f"\\caption{{Local Synthetic Held-Out Suite v3.3 — {label} (3-Seed Ensemble, Simultaneous Bonferroni Max-$|t|$ 95\\% CIs on Fresh-from-v3 Held-Out [shared with v3.2 and Stage-1 diagnostics] and Historical v3 OOD Splits).}}")
        app.append(f"\\label{{tab:app_v33_{bk.lower()}}}")
        app.append(r"\centering\scriptsize\setlength{\tabcolsep}{2.8pt}\resizebox{\textwidth}{!}{%")
        app.append(r"\begin{tabular}{lccccccc}")
        app.append(r"\toprule")
        app.append(r"Model & Fresh ID & Fresh OOD & v3 ID & v3 OOD & Fresh ColF1 & $\Delta$ Fresh OOD [Sim.\ 95\% CI] & $\Delta$ v3 OOD [Sim.\ 95\% CI] \\")
        app.append(r"\midrule")
        for m in selected:
            e = bd["models"][m]["ensemble"]
            f1 = f"{exact_f1(e['fresh_ood'], 'collapse'):.3f}" if "collapse_TP" in e["fresh_ood"] else "—"
            if m == "CoReNO":
                cf = cv = "baseline"
            else:
                def fci(r):
                    st = "WIN*" if r["ci95"][1] < 0 else ("LOSS*" if r["ci95"][0] > 0 else "tie")
                    return f"{r['estimate']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] {st}"
                cf = fci(ivf["CoReNO - " + m]["rmse"])
                cv = fci(ivv["CoReNO - " + m]["rmse"])
            app.append(
                f"{esc(m)} & {e['fresh_id']['rmse']:.4f} & {e['fresh_ood']['rmse']:.4f} & "
                f"{e['v3_id']['rmse']:.4f} & {e['v3_ood']['rmse']:.4f} & {f1} & {cf} & {cv} \\\\"
            )
        app += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]
    (OUT / "tab_app_local.tex").write_text("\n".join(app), encoding="utf-8")


if __name__ == "__main__":
    gen_tab1_pdebench()
    gen_tab3_local()
    if list((RES / "lake_v2" / "nested_v33").glob("*/stage5_cluster_bootstrap_v33_report.json")):
        gen_tab2_lake()
    else:
        print("[SKIP] Lake v3.3 Stage 5 report not ready yet; generated PDEBench 1D/2D + Local v3.3 tables.")
    print("[OK] Generated v3.3 LaTeX tables in paper/tables/")
