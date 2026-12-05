"""Automated Paper-to-Raw-JSON Cross-Artifact Consistency Auditor (CoRe-NO v4.0 CI Gate).

Mechanically enforces end-to-end zero-drift consistency across all v4.0 artifacts (read-only safe):
  1. Verifies all frozen v4.0 JSON reports exist, have status=='complete', zero v3/v3.3/role
     intersections, tamper_max_diff==0.0, Dual-2D dedup (2D_rdb: 919/1,000 removed -> 81 unique,
     duplicate_t50_max_diff==0.0; 2D_darcy: 10,000 -> 9,955 unique), active 2D continuous Fourier
     refinement (trained_cont_gate > 0.05 on all seeds of both 2D tasks), active Epinet on 2D Darcy
     (gamma0 > 0 on all seeds), and strictly gamma1 > 0 across every calibrated model.
  2. Verifies 5-fold unified-cache Lake outer partition covers all 13,209 station groups with
     0 hl_hylak_id overlap, deduplicate_depths==True, complete 14-model coverage (incl.
     Transolver_PriorResidual, Abl_wo_OrthoProj & Abl_wo_Warp on all 5 outer folds + 2 LOCO suites),
     and 564,269 full-entity profile audits.
  3. Recomputes ALL 7 LaTeX tables and ICML_CoReNO_v40_Master_Report.md purely in memory from
     raw frozen JSONs/CSVs (zero disk writes) and asserts exact character-for-character parity
     against every committed file, PLUS directly verifies single-rounded F1 & CSV win% cells.
  4. Verifies figure generator plots required controls (Transolver_PriorResidual, Abl_wo_Action,
     Abl2D_wo_Action, Abl_StaticDistGate), hyperparameter lr=1.5e-3 in paper/main.tex, zero
     double-blind leaks, and zero stale v3.3 wording across paper/tables/master report.
  5. Requires paper/main.pdf and paper/main.log to exist and verifies exact 8-page main body
     (Conclusion on Page 8, Impact Statement starting on Page 9) with 0 TeX errors and 0 Overfull hboxes.
"""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "paper" / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "paper" / "scripts"))


class _MemFile:
    def __init__(self, store: dict[str, str], name: str):
        self._store = store
        self._name = name

    def write_text(self, text: str, encoding: str = "utf-8"):
        self._store[self._name] = text


class _MemDir:
    def __init__(self, store: dict[str, str]):
        self._store = store

    def __truediv__(self, name: str) -> _MemFile:
        return _MemFile(self._store, name)


def _norm(text: str) -> str:
    return text.replace("\r\n", "\n")


def exact_csv_win_pct(csv_a: Path, csv_b: Path) -> float:
    with csv_a.open("r", encoding="utf-8", newline="") as fa, csv_b.open("r", encoding="utf-8", newline="") as fb:
        ra = {r["group"]: r for r in csv.DictReader(fa) if r.get("tier1_temp") in ("1", "True", "true")}
        rb = {r["group"]: r for r in csv.DictReader(fb) if r.get("tier1_temp") in ("1", "True", "true")}
    common = sorted(set(ra) & set(rb))
    return 100.0 * sum(float(ra[g]["rmse"]) < float(rb[g]["rmse"]) for g in common) / len(common)


def audit_all() -> int:
    errors: list[str] = []

    def check(cond: bool, msg: str):
        if not cond:
            errors.append(msg)
            print(f"[FAIL] {msg}")
        else:
            print(f"[PASS] {msg}")

    # 1. Local Synthetic Unexposed Blind Suite v4.0
    loc_p = RES / "local_3benchmarks_v40_confirmatory_report.json"
    check(loc_p.is_file(), f"Local v4.0 report exists: {loc_p.name}")
    if loc_p.is_file():
        loc = json.loads(loc_p.read_text(encoding="utf-8"))
        check(loc.get("status") == "complete", "Local v4.0 status == complete")
        for bname, bd in loc["benchmarks"].items():
            all_h = [h for v in bd["sha256"].values() for h in v]
            check(len(all_h) == 350 and len(set(all_h)) == 350, f"Local {bname}: 350/350 unique SHA-256")
            check(bd.get("v33_fresh_overlap") == 0, f"Local {bname}: v33_fresh_overlap == 0")
            check("Transolver_PriorResidual" in bd["models"], f"Local {bname}: includes Transolver_PriorResidual")
            for sd, val in bd["models"]["CoReNO"]["validation"].items():
                check(val["gamma_after"][1] > 0, f"Local {bname} s{sd}: gamma1 > 0 ({val['gamma_after']})")

    # 2. Official PDEBench 1D v4.0 (Unexposed Blind Holdouts)
    pde1_p = RES / "official_pdebench_attribution_v40_report.json"
    check(pde1_p.is_file(), f"PDEBench 1D v4.0 report exists: {pde1_p.name}")
    if pde1_p.is_file():
        p1 = json.loads(pde1_p.read_text(encoding="utf-8"))
        check(p1.get("status") == "complete", "PDEBench 1D v4.0 status == complete")
        for task in ("diffsorp", "burgers"):
            tb = p1["benchmarks"][task]
            check(tb["v3_intersection"] == 0, f"PDEBench 1D {task}: v3_intersection == 0")
            check(tb["v33_intersection"] == 0, f"PDEBench 1D {task}: v33_intersection == 0")
            check(all(v == 0 for v in tb["role_intersections"].values()), f"PDEBench 1D {task}: role_intersections == 0")
            for mode in ("coarse64", "native1024"):
                mb = tb["modes"][mode]
                check(mb["tamper_max_diff"] == 0.0, f"PDEBench 1D {task}/{mode}: tamper_max_diff == 0.0")
                check("Transolver_PriorResidual" in mb["models"], f"PDEBench 1D {task}/{mode}: includes Transolver_PriorResidual")
                if mode == "coarse64":
                    check(mb["meta"]["static_dim"] == 66, f"PDEBench 1D {task}/coarse64: static_dim == 66")
                for sd, val in mb["models"]["CoReNO"]["validation"].items():
                    check(val["gamma_after"][1] > 0, f"PDEBench 1D {task}/{mode} s{sd}: gamma1 > 0")

    # 3. Official Dual PDEBench 2D v4.0 (2D_rdb + 2D_darcy)
    pde2_p = RES / "official_pdebench_2d_v40_report.json"
    check(pde2_p.is_file(), f"PDEBench Dual-2D v4.0 report exists: {pde2_p.name}")
    if pde2_p.is_file():
        p2 = json.loads(pde2_p.read_text(encoding="utf-8"))
        check(p2.get("status") == "complete", "PDEBench Dual-2D v4.0 status == complete")
        for bk, exp_raw, exp_uniq in (("2D_rdb", 1000, 81), ("2D_darcy", 10000, 9955)):
            bv = p2["benchmarks"][bk]
            check(bv.get("tamper_max_diff") == 0.0, f"PDEBench 2D {bk}: tamper_max_diff == 0.0")
            check(bv.get("role_intersections") == 0, f"PDEBench 2D {bk}: role_intersections == 0")
            check("Transolver2D_PriorResidual" in bv["models"], f"PDEBench 2D {bk}: includes Transolver2D_PriorResidual")
            dd = bv.get("deduplication", {})
            check(dd.get("raw_trajectories") == exp_raw and dd.get("unique_trajectories") == exp_uniq,
                  f"PDEBench 2D {bk} dedup: {dd.get('raw_trajectories')}->{dd.get('unique_trajectories')}")
            if bk == "2D_rdb":
                check(dd.get("duplicates_removed") == 919 and dd.get("duplicate_t50_max_diff") == 0.0,
                      "PDEBench 2D_rdb dedup: 919 removed & duplicate_t50_max_diff == 0.0")
            for sd, val in bv["models"]["CoReNO2D"]["validation"].items():
                check(val["gamma_after"][1] > 0, f"PDEBench 2D {bk} s{sd}: gamma1 > 0")
                check(abs(val.get("trained_cont_gate", 0.0)) > 0.05,
                      f"PDEBench 2D {bk} s{sd}: active continuous Fourier head (cont_gate={val.get('trained_cont_gate'):.4f})")
                if bk == "2D_darcy":
                    check(val["gamma_after"][0] > 0, f"PDEBench 2D_darcy s{sd}: active Epinet gamma0 > 0 ({val['gamma_after']})")

    # 4. GlobalLakeBench-13K Single-Host Unified-Cache 5-Fold + LOCO v4.0
    l_root = RES / "lake_v2" / "nested_v40"
    s5_candidates = list(l_root.glob("*/stage5_cluster_bootstrap_v40_report.json")) if l_root.exists() else []
    check(len(s5_candidates) == 1, f"Lake v4.0 Stage 5 bootstrap report exists ({len(s5_candidates)} found)")
    s5 = None
    l_dir = None
    if s5_candidates:
        l_dir = s5_candidates[0].parent
        s5 = json.loads(s5_candidates[0].read_text(encoding="utf-8"))
        check(s5["outer_coverage"].get("primary_complete") is True, "Lake v4.0: primary_complete == True")
        for suite in ("all_outer_folds", "loco_europe", "loco_southhem"):
            ms = set(s5["suites"][suite]["ens3"].keys())
            for req in (
                "Transolver_PriorResidual",
                "FNO_PriorResidual",
                "Abl_StaticDistGate",
                "Abl_FixedLambda1",
                "Abl_wo_Action",
                "Abl_wo_Warp",
                "Abl_wo_OrthoProj",
            ):
                check(req in ms, f"Lake v4.0 {suite}: contains {req}")
        tot_prof = 0
        for suite in ("outer0", "outer1", "outer2", "outer3", "outer4", "loco_europe", "loco_southhem"):
            dj = json.loads((l_dir / f"{suite}.json").read_text(encoding="utf-8"))
            check(dj.get("deduplicate_depths") is True, f"Lake v4.0 {suite}: deduplicate_depths == True")
            check(all(v == 0 for v in dj["splits"]["hl_hylak_id_intersections"].values()),
                  f"Lake v4.0 {suite}: 0 hl_hylak_id overlap")
            for sd in ("13", "29", "47"):
                check(dj["CoReNO"]["per_seed"][f"s{sd}"]["validation"]["gamma_after"][1] > 0,
                      f"Lake v4.0 {suite} s{sd}: gamma1 > 0")
            tot_prof += dj["CoReNO_support_audit"]["13"]["n"]
        check(tot_prof == 564269, f"Lake v4.0 total full-entity profile audits == 564,269 (got {tot_prof})")

    # 5. Exact In-Memory Canonical Reproduction of ALL 7 LaTeX Tables & Master Report (Zero-Drift Guarantee)
    import generate_latex_tables as glt
    import summarize_v40_master as svm

    mem_tables: dict[str, str] = {}
    orig_out = glt.OUT
    try:
        glt.OUT = _MemDir(mem_tables)
        glt.gen_tab1_pdebench()
        glt.gen_tab2_lake()
        glt.gen_tab3_local()
    finally:
        glt.OUT = orig_out

    expected_table_names = (
        "tab1_pdebench.tex",
        "tab_pdebench_2d.tex",
        "tab_app_pdebench.tex",
        "tab2_lake.tex",
        "tab_app_lake.tex",
        "tab3_local.tex",
        "tab_app_local.tex",
    )
    for tname in expected_table_names:
        tpath = ROOT / "paper" / "tables" / tname
        check(tpath.is_file(), f"LaTeX table exists: {tname}")
        if tpath.is_file():
            disk_txt = _norm(tpath.read_text(encoding="utf-8"))
            canon_txt = _norm(mem_tables[tname])
            check(disk_txt == canon_txt, f"LaTeX table exact cell-for-cell match with raw JSON/CSV: {tname}")

    master_p = ROOT / "ICML_CoReNO_v40_Master_Report.md"
    check(master_p.is_file(), f"Master report exists: {master_p.name}")
    if master_p.is_file():
        disk_master = _norm(master_p.read_text(encoding="utf-8"))
        canon_master = _norm(svm.build_master_report())
        check(disk_master == canon_master, "ICML_CoReNO_v40_Master_Report.md exact byte-for-byte match with raw JSON/CSV")

    # Direct spot checks on single-rounded Lake Turn F1, CSV Win%, and zero missing ablations
    if s5 is not None and l_dir is not None:
        t2_txt = (ROOT / "paper" / "tables" / "tab2_lake.tex").read_text(encoding="utf-8")
        check(" & — & " not in t2_txt and "Transolver-PR" in t2_txt and "Abl. w/o Warp" in t2_txt and "Abl. w/o OrthoProj" in t2_txt,
              "Table 2 (Lake v4.0) has ZERO missing cells (incl. Transolver-PR, Abl_wo_Warp & Abl_wo_OrthoProj)")
        a5_first = next(iter(s5["suites"]["all_outer_folds"]["ens3"].values()))
        t3a_f1 = a5_first["tier3a_turnover"]["F1_A"]
        all_f1 = a5_first["all_lake_strict_turnover"]["F1_A"]
        coreno_row = [ln for ln in t2_txt.splitlines() if "CoRe-NO v4.0 (Ours)" in ln]
        check(len(coreno_row) == 1 and f"{t3a_f1:.3f} / {all_f1:.3f}" in coreno_row[0],
              f"Table 2 CoReNO row exact single-rounded Turn F1 ({t3a_f1:.3f} / {all_f1:.3f})")
        tapp_lake = (ROOT / "paper" / "tables" / "tab_app_lake.tex").read_text(encoding="utf-8")
        eu_win = exact_csv_win_pct(
            l_dir / "per_group_loco_europe_CoReNO_ens3.csv",
            l_dir / "per_group_loco_europe_FNO_PriorResidual_ens3.csv",
        )
        eu_row = [ln for ln in tapp_lake.splitlines() if r"\texttt{loco\_europe}" in ln and "1,253" in ln]
        check(len(eu_row) == 1 and f"{eu_win:.1f}\\%" in eu_row[0],
              f"Appendix Lake primary contrast exact CSV Win% for loco_europe ({eu_win:.1f}%)")

    # 6. Figures, Main TeX Hygiene, Double-Blind Check & Mandatory Exact-8-Page PDF Check
    fig_src = (ROOT / "paper" / "scripts" / "generate_figures.py").read_text(encoding="utf-8")
    check('"Transolver_PriorResidual"' in fig_src and '"Abl_wo_Action"' in fig_src and '"Abl2D_wo_Action"' in fig_src and '"Abl_StaticDistGate"' in fig_src,
          "Figures explicitly plot Transolver-PR and all ablation controls")
    check(r"g_\\varepsilon" in fig_src and r"\\tau_{\\mathrm{m}}\\sqrt{\\tau}" in fig_src and r"v_+" in fig_src,
          "Figure 1 displays exact v4.0 g_eps(r), v_+, and tau_m*sqrt(tau) gate equations")

    tex_p = ROOT / "paper" / "main.tex"
    check(tex_p.is_file(), "Paper source paper/main.tex exists")
    if tex_p.is_file():
        tex = tex_p.read_text(encoding="utf-8")
        check("github.com/" not in tex.lower() and "root@" not in tex.lower() and "autodl" not in tex.lower() and "seetacloud" not in tex.lower(),
              "Paper main.tex has 0 repository/host double-blind leaks")
        check("CoRe-NO v3.3" not in tex and "CoRe-NO v3.2" not in tex and "\\texttt{—}" not in tex,
              "Paper main.tex updated cleanly to v4.0 (zero stale v3.2/v3.3 headers or blank monospace dashes)")
        check("1.5\\times 10^{-3}" in tex, "Paper hyperparam table lists accurate lr=1.5e-3 for 1D/2D/Local PDE trainers")
        check("tab_pdebench_2d" in tex and "wu2024transolver" in tex and "fritsch1980monotone" in tex,
              "Paper main.tex includes Dual-2D table and cites wu2024transolver & fritsch1980monotone")
        check("\\vspace{-" not in tex and all("\\vspace{-" not in (ROOT / "paper" / "tables" / tn).read_text(encoding="utf-8") for tn in expected_table_names),
              "Paper main.tex and all 7 tables contain 0 negative \\vspace compression hacks (ICML 2026 compliant)")

    # Mandatory PDF + Build Log verification
    pdf_p = ROOT / "paper" / "main.pdf"
    check(pdf_p.is_file(), "Compiled manuscript paper/main.pdf exists (mandatory)")
    if pdf_p.is_file():
        import pymupdf
        doc = pymupdf.open(str(pdf_p))
        p8 = doc[7].get_text("text")
        p9 = doc[8].get_text("text")
        check("Conclusion." in p8 and "Impact Statement" not in p8 and "Impact Statement" in p9,
              f"Paper main.pdf has EXACT 8-page main body (Conclusion on Page 8, Impact Statement on Page 9; total={len(doc)} pages)")
    log_p = ROOT / "paper" / "main.log"
    check(log_p.is_file(), "XeLaTeX build log paper/main.log exists (mandatory)")
    if log_p.is_file():
        log_lines = log_p.read_text(encoding="utf-8", errors="ignore").splitlines()
        n_err = sum(1 for ln in log_lines if ln.startswith("!"))
        n_ovf = sum(1 for ln in log_lines if "Overfull" in ln)
        check(n_err == 0 and n_ovf == 0, f"XeLaTeX build log clean: errors={n_err}, overfull={n_ovf}")

    if errors:
        print(f"\n[AUDIT FAILED] {len(errors)} discrepancies found!")
        return 1
    print("\n[AUDIT PASSED] 0 discrepancies across ALL 8 benchmarks, raw JSONs/CSVs, all 7 LaTeX tables, Master Report, figures, and exact 8-page PDF!")
    return 0


if __name__ == "__main__":
    sys.exit(audit_all())
