r"""Strictly Read-Only Zero-Drift Consistency Auditor for the ICML 2026 Oral Submission (LSFC-NO).

NEVER writes or mutates any file during auditing. Verifies:
  1. Independent fp64 verification of Theorems 1-5 (`results/lsfc_theorem_verification_report.json`).
  2. Exact raw byte-for-byte parity (`read_bytes() == fresh.encode('utf-8')`) of all 6 LaTeX tables
     using `write=False` in `generate_oral_tables.py`.
  3. Strict ECCO manifest, split-date, checkpoint-hash, and 263-cell Pacific mask checks (`--strict-ecco`).
  4. Prose, operator-equation, and Figure-1 panel correspondence checks in `paper/main.tex`.
  5. Double-blind hygiene across `paper/main.tex` AND all tracked text files (`git ls-files`).
  6. Exact 8-page ICML main body in `paper/main.pdf` and clean XeLaTeX log (`Overfull \hbox <= 2.0 pt`).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper" / "scripts"))
import generate_oral_tables as gen


def _check_split_dates(split_man: dict, label: str, errors: list) -> None:
    tr = split_man["train"]
    va = split_man["val"]
    te = split_man["test"]
    if tr["target_date_max"] > "2015-12-31":
        errors.append(f"{label}: train target leaks past 2015 ({tr['target_date_max']})")
    if va["input_date_min"] < "2016-01-01" or va["target_date_max"] > "2016-12-31":
        errors.append(f"{label}: val dates cross year boundary ({va['input_date_min']}..{va['target_date_max']})")
    if te["input_date_min"] < "2017-01-01" or te["target_date_max"] > "2017-12-31":
        errors.append(f"{label}: test dates cross year boundary ({te['input_date_min']}..{te['target_date_max']})")


def audit(strict_ecco: bool = False, allow_missing_log: bool = False) -> bool:
    errors: list[str] = []

    # 1. Theorems 1-5 fp64 report
    thm_p = ROOT / "results" / "lsfc_theorem_verification_report.json"
    if not thm_p.exists():
        errors.append("Missing results/lsfc_theorem_verification_report.json")
    else:
        rep = json.loads(thm_p.read_text(encoding="utf-8"))
        if not rep.get("all_pass", False):
            errors.append("Theorems 1-5 fp64 report all_pass is False")
        for k in (
            "theorem1_conservation",
            "theorem2_locality_and_barrier",
            "theorem3_contraction_and_v61_convergence",
            "theorem4_post_limiter_fct",
            "theorem5_autodiff_gradcheck",
        ):
            if not rep.get(k, {}).get("pass", False):
                errors.append(f"{k} did not pass in fp64 report")
        t3 = rep.get("theorem3_contraction_and_v61_convergence", {})
        if t3.get("hybrid_E_G_symmetry_rel_err", 1.0) >= 1e-12:
            errors.append("Theorem 3 hybrid_E_G_symmetry_rel_err >= 1e-12")
        if t3.get("rank6_hybrid_rel_dist_at_k64", 1.0) >= 5e-2:
            errors.append("Theorem 3 rank6_hybrid_rel_dist_at_k64 >= 5e-2")
        t4 = rep.get("theorem4_post_limiter_fct", {})
        if t4.get("zero_headroom_1e31_min_u", -1.0) < 0.0:
            errors.append("Theorem 4 zero_headroom_1e31_min_u < 0.0")

    # 2. Strictly READ-ONLY byte-for-byte LaTeX table parity with verified JSONs on disk
    tab_dir = ROOT / "paper" / "tables"
    builders = {
        "tab1_swe_128x256.tex": gen.build_tab1_swe128,
        "tab2_ecco_natl.tex": gen.build_tab2_ecco,
        "tab3_swe64_depth.tex": gen.build_tab3_swe64_depth,
        "tab_app_theorems.tex": gen.build_tab_app_theorems,
        "tab_app_latency.tex": gen.build_tab_app_swe128_detail,
        "tab_app_swe128_perseed.tex": gen.build_tab_app_swe128_perseed,
    }
    for fname, fn in builders.items():
        p = tab_dir / fname
        if not p.exists():
            errors.append(f"Missing generated table {fname}")
            continue
        on_disk_bytes = p.read_bytes()
        try:
            fresh_bytes = fn(write=False).encode("utf-8")
        except Exception as exc:
            errors.append(f"Failed to regenerate {fname} in memory: {exc}")
            continue
        if on_disk_bytes != fresh_bytes:
            errors.append(f"Byte-level drift detected in {fname}: disk bytes differ from JSON-generated table")
        if strict_ecco and fname == "tab2_ecco_natl.tex" and b"PENDING_ECCO_DATA" in on_disk_bytes:
            errors.append("tab2_ecco_natl.tex still contains PENDING_ECCO_DATA placeholder")

    # 3. Strict ECCO manifest, split dates, checkpoint SHA-256, and 263-cell Pacific mask checks
    if strict_ecco:
        decco = ROOT / "results" / "ecco_natl_v4r4"
        man_p = decco / "ecco_split_closure_manifest.json"
        if not man_p.exists():
            errors.append("Missing results/ecco_natl_v4r4/ecco_split_closure_manifest.json")
        else:
            man = json.loads(man_p.read_text(encoding="utf-8"))
            _check_split_dates(man["splits"], "manifest", errors)
            if man["grid"]["n_pacific_intervention_cells"] != 263:
                errors.append(f"Expected 263 Pacific cells in manifest, got {man['grid']['n_pacific_intervention_cells']}")
            for yr in ("2014", "2015", "2016", "2017"):
                if man["annual_closure_and_transport"][yr]["n_excluded_by_1pct_closure_gate"] != 0:
                    errors.append(f"Year {yr} had non-zero closure gate exclusions")

        base_p = decco / "ecco_baselines_2017.json"
        if not base_p.exists():
            errors.append("Missing results/ecco_natl_v4r4/ecco_baselines_2017.json")
        else:
            base = json.loads(base_p.read_text(encoding="utf-8"))
            if "split_manifest" not in base:
                errors.append("ecco_baselines_2017.json missing split_manifest")
            else:
                _check_split_dates(base["split_manifest"], "ecco_baselines_2017", errors)

        ecco_files = [
            f"res_ecco_{mode}_s{s}.json"
            for mode in ("unconstrained", "mean_fix", "probconserv", "direct_fv_fct", "lsfc_fixed", "lsfc_learned")
            for s in (42, 43, 44)
        ] + ["res_ecco_v61_hdiv_fp64_s42.json"]
        for fn in ecco_files:
            fp = decco / fn
            if not fp.exists():
                errors.append(f"Missing ECCO JSON {fn}")
                continue
            rec = json.loads(fp.read_text(encoding="utf-8"))
            sha = rec.get("ckpt_sha256", "")
            if not (isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)):
                errors.append(f"{fn} missing valid 64-hex ckpt_sha256")
            if "split_manifest" not in rec:
                errors.append(f"{fn} missing split_manifest")
            else:
                _check_split_dates(rec["split_manifest"], fn, errors)
            cb = rec["eval_test_2017"]["continental_barrier_test"]
            if cb.get("n_pacific_cells") != 263:
                errors.append(f"{fn}: expected n_pacific_cells=263, got {cb.get('n_pacific_cells')}")
            if rec["mode"] in ("lsfc_fixed", "lsfc_learned"):
                if cb["atlantic_leak_max_GJ_m2"] != 0.0 or cb["intra_atl_trop_to_subpolar_max_GJ_m2"] != 0.0:
                    errors.append(f"{fn}: non-zero LSFC Intervention A leak")

        if not (ROOT / "paper" / "figures" / "fig3_ecco_natl_rapid.pdf").exists():
            errors.append("Missing paper/figures/fig3_ecco_natl_rapid.pdf")

        # 3b. SWE HEAD profiling + checkpoint SHA + bitwise Eager & compiled 120h parity
        dswe = ROOT / "results" / "swe_w3_128x256"
        prof_p = dswe / "profile_compiled_128x256_s42.json"
        ver_p = dswe / "verify_compiled_rollout_head_s42.json"
        if not prof_p.exists() or not ver_p.exists():
            errors.append("Missing SWE HEAD profile or rollout verification JSON")
        else:
            import hashlib
            h_src = hashlib.sha256()
            for rel in ("core_no/subspace_flux.py", "core_no/models_earth.py", "earth_bench/swe_sphere.py"):
                h_src.update((ROOT / rel).read_bytes())
            expected_head_sha = h_src.hexdigest()[:16]
            prof = json.loads(prof_p.read_text(encoding="utf-8"))
            ver = json.loads(ver_p.read_text(encoding="utf-8"))
            if not prof.get("reusable_mesh_cache") or not ver.get("reusable_mesh_cache"):
                errors.append("SWE HEAD profile/verify JSON missing reusable_mesh_cache=True")
            if prof.get("head_code_sha") != expected_head_sha or ver.get("head_code_sha") != expected_head_sha:
                errors.append(
                    f"SWE HEAD head_code_sha mismatch: prof={prof.get('head_code_sha')} ver={ver.get('head_code_sha')} expected={expected_head_sha}"
                )
            for mk in ("unconstrained", "mean_fix", "probconserv", "direct_fv_fct", "lsfc_fixed", "lsfc_learned", "v61_hdiv_fp64"):
                pm = prof["models"].get(mk, {})
                vm = ver["models"].get(mk, {})
                sha_p = pm.get("ckpt_sha256", "")
                sha_v = vm.get("ckpt_sha256", "")
                valid_hex = isinstance(sha_p, str) and len(sha_p) == 64 and all(c in "0123456789abcdef" for c in sha_p)
                if not (valid_hex and sha_p == sha_v):
                    errors.append(f"SWE {mk}: missing, non-hex, or mismatched 64-hex ckpt_sha256 between profile and verify JSON")
                if pm.get("max_abs_diff_4horizons_vs_recorded", 1.0) > 1e-12:
                    errors.append(f"SWE {mk}: HEAD Eager 4-horizon diff vs recorded exceeds 1e-12")
                if mk != "v61_hdiv_fp64":
                    comp = pm.get("compiled", {})
                    if not comp.get("rollout_rel_l2"):
                        errors.append(f"SWE {mk}: missing compiled 120h rollout_rel_l2")
                    else:
                        fld_p = comp.get("max_norm_field_diff_120h")
                        fld_v = vm.get("max_norm_field_diff_120h_compiled_vs_eager")
                        d120_p = comp.get("abs_diff_120h_vs_eager")
                        d120_v = vm.get("abs_diff_120h_compiled_vs_eager_head")
                        if not (isinstance(fld_p, (int, float)) and isinstance(fld_v, (int, float)) and fld_p == fld_v):
                            errors.append(f"SWE {mk}: missing or mismatched fieldwise 120h diff between profile and verify JSON")
                        if not (isinstance(d120_p, (int, float)) and isinstance(d120_v, (int, float)) and d120_p == d120_v):
                            errors.append(f"SWE {mk}: missing or mismatched scalar 120h compiled diff between profile and verify JSON")

    # 4. Prose, operator-equation, Figure 1 correspondence, and double-blind checks in paper/main.tex
    tex_p = ROOT / "paper" / "main.tex"
    tex = tex_p.read_text(encoding="utf-8")
    tex_nocomment = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())
    if re.search(r"\\vspace\*?\{\s*-", tex_nocomment):
        errors.append("Negative \\vspace hack detected in paper/main.tex")
    if re.search(r"\\usepackage\[[^\]]*(accepted|preprint)[^\]]*\]\{icml2026\}", tex_nocomment):
        errors.append("Non-double-blind icml2026 option detected in paper/main.tex")
    if "H_{\\mathrm{elem}}" not in tex_nocomment:
        errors.append("paper/main.tex missing exact implemented hybrid operator H_{\\mathrm{elem}}")
    if "Intervention~A" not in tex_nocomment or "Intervention~B" not in tex_nocomment:
        errors.append("paper/main.tex must explicitly distinguish Intervention~A and Intervention~B")
    if "0.2649" in tex_nocomment:
        errors.append("Stale SWE s42 GW6 typo 0.2649 found in paper/main.tex (exact value is 0.2690)")
    if "0.5273" in tex_nocomment or "0.5177" in tex_nocomment:
        errors.append("Stale 64x128 120h numbers (0.5273/0.5177) found in paper/main.tex (exact: 0.3460/0.3487)")
    if "1-ULP" in tex_nocomment:
        errors.append("Disproved 1-ULP Zalesak floating-point bound claim still in paper/main.tex")
    if "227.31" in tex_nocomment or "34.6" in tex_nocomment or "37.7" in tex_nocomment or "18.6\\times" in tex_nocomment:
        errors.append("Stale pre-HEAD SWE/ECCO latency or speedup token found in paper/main.tex")
    if "31.4" in tex_nocomment and "4.74" in tex_nocomment:
        errors.append("Unsupported VRAM claim (31.4 -> 4.74 GB) still in paper/main.tex")
    # Figure 1 caption must match rendered panels: (a) prior trade-offs, (b) LSFC-NO architecture, (c) fp64 contraction
    m_fig1 = re.search(r"\\label\{fig:paradigm\}", tex_nocomment)
    if m_fig1:
        fig1_ctx = tex_nocomment[max(0, m_fig1.start() - 1800) : m_fig1.start()]
        if "(\\textbf{a})" not in fig1_ctx or "(\\textbf{b})" not in fig1_ctx or "(\\textbf{c})" not in fig1_ctx:
            errors.append("Figure 1 caption missing (a)/(b)/(c) panel labels")
        if "causality cone" in fig1_ctx.lower() or "propagation cone" in fig1_ctx.lower():
            errors.append("Figure 1 caption still claims phantom causality/propagation-cone panel")

    # 5. Repo-wide hygiene scan across ALL tracked text files (not just main.tex!)
    global_forbidden = ("github.com/", "c:\\users", "d:\\gemini", "d:\\anaconda", "seetacloud")
    oral_forbidden = ("autodl-tmp", "/autodl-fs")
    try:
        tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines()
    except Exception:
        tracked = ["paper/main.tex"]
    for rel in tracked:
        if rel in ("scripts/audit_oral_consistency.py", "scripts/audit_paper_consistency.py"):
            continue
        p = ROOT / rel
        if not p.exists() or p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg", ".npz", ".pt", ".pyc"):
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        except Exception:
            continue
        for tok in global_forbidden:
            if tok in txt:
                errors.append(f"Forbidden workstation/identifying token '{tok}' in tracked file {rel}")
        if rel.startswith(("paper/", "core_no/", "earth_bench/", "results/")):
            for tok in oral_forbidden:
                if tok in txt:
                    errors.append(f"Forbidden server-path token '{tok}' in tracked file {rel}")

    # 6. Compiled PDF exact 8-page main body + clean XeLaTeX log
    pdf_p = ROOT / "paper" / "main.pdf"
    log_p = ROOT / "paper" / "main.log"
    if not pdf_p.exists():
        errors.append("Missing compiled paper/main.pdf")
    else:
        import pymupdf
        doc = pymupdf.open(str(pdf_p))
        impact_page = None
        for idx, page in enumerate(doc, 1):
            t = page.get_text()
            if "Impact Statement" in t and impact_page is None:
                impact_page = idx
        if impact_page != 9:
            errors.append(f"ICML main-body page limit mismatch: 'Impact Statement' starts on page {impact_page} (expected 9 => exact 8-page main body)")
        doc.close()

    log_status = "clean log"
    if log_p.exists():
        log_txt = log_p.read_text(encoding="utf-8", errors="replace")
        if "There were undefined citations" in log_txt or "There were undefined references" in log_txt:
            errors.append("Undefined citations or references in paper/main.log")
        for err_ln in log_txt.splitlines():
            if err_ln.startswith("! ") or "Misplaced alignment tab" in err_ln or "LaTeX Error:" in err_ln:
                errors.append(f"LaTeX build error in paper/main.log: {err_ln.strip()}")
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt):
            pt = float(m.group(1))
            if pt > 2.0:
                errors.append(f"Overfull \\hbox ({pt:.2f}pt > 2.0pt) in paper/main.log")
    else:
        log_status = "log MISSING (skipped)"
        if strict_ecco and not allow_missing_log:
            errors.append("Missing paper/main.log under --strict-ecco (compile paper/main.tex or pass --allow-missing-log)")

    if errors:
        print("AUDIT FAILED:")
        for e in errors:
            print("  -", e)
        return False
    print(f"READ-ONLY AUDIT PASSED (strict_ecco={strict_ecco}): 0 bytes written, 5/5 fp64 theorems, 6/6 byte-exact tables, exact 8-page main body, clean hygiene, {log_status}!")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-ecco", action="store_true")
    ap.add_argument("--allow-missing-log", action="store_true")
    args = ap.parse_args()
    ok = audit(strict_ecco=args.strict_ecco, allow_missing_log=args.allow_missing_log)
    sys.exit(0 if ok else 1)
