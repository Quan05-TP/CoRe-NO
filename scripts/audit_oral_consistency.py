"""Mechanical Zero-Drift Consistency Auditor for the ICML 2026 Oral Submission (LSFC-NO).

Verifies:
  1. Independent fp64 verification of Theorems 1-5 (`results/lsfc_theorem_verification_report.json`: all_pass == True).
  2. Exact byte-for-byte regeneration parity of all 6 LaTeX tables against verified JSONs on disk.
  3. Zero pending stubs (when --strict-ecco is set, verifies full 3-seed ECCO v4r4 JSONs + Fig 3 PDF exist).
  4. Double-blind hygiene and zero negative \\vspace in `paper/main.tex`.
  5. Exact 8-page ICML main body in `paper/main.pdf` (Impact Statement / References start on page 9)
     and zero undefined citations/references or severe Overfull \\hbox (> 2.0 pt) in `paper/main.log`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper" / "scripts"))
import generate_oral_tables as gen


def audit(strict_ecco: bool = False) -> bool:
    errors = []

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

    # 2. Exact LaTeX table parity with verified JSONs on disk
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
        on_disk = p.read_text(encoding="utf-8")
        fresh = fn()
        if on_disk != fresh:
            errors.append(f"Drift detected in {fname}: disk contents differ from JSON-generated table")
        if strict_ecco and fname == "tab2_ecco_natl.tex" and "PENDING_ECCO_DATA" in on_disk:
            errors.append("tab2_ecco_natl.tex still contains PENDING_ECCO_DATA placeholder")

    # 3. Strict ECCO 3-seed + Figure 3 completeness check
    if strict_ecco:
        decco = ROOT / "results" / "ecco_natl_v4r4"
        if not (decco / "ecco_baselines_2017.json").exists():
            errors.append("Missing results/ecco_natl_v4r4/ecco_baselines_2017.json")
        for mode in ("unconstrained", "mean_fix", "probconserv", "direct_fv_fct", "lsfc_fixed", "lsfc_learned"):
            for s in (42, 43, 44):
                if not (decco / f"res_ecco_{mode}_s{s}.json").exists():
                    errors.append(f"Missing ECCO JSON res_ecco_{mode}_s{s}.json")
        if not (decco / "res_ecco_v61_hdiv_fp64_s42.json").exists():
            errors.append("Missing ECCO JSON res_ecco_v61_hdiv_fp64_s42.json")
        if not (ROOT / "paper" / "figures" / "fig3_ecco_natl_rapid.pdf").exists():
            errors.append("Missing paper/figures/fig3_ecco_natl_rapid.pdf")

    # 4. Double-blind & layout hygiene on paper/main.tex
    tex_p = ROOT / "paper" / "main.tex"
    tex = tex_p.read_text(encoding="utf-8")
    tex_nocomment = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())
    if re.search(r"\\vspace\*?\{\s*-", tex_nocomment):
        errors.append("Negative \\vspace hack detected in paper/main.tex")
    if re.search(r"\\usepackage\[[^\]]*(accepted|preprint)[^\]]*\]\{icml2026\}", tex_nocomment):
        errors.append("Non-double-blind icml2026 option detected in paper/main.tex")
    for forbidden in ("github.com/", "C:\\Users", "D:\\Gemini", "seetacloud", "autodl"):
        if forbidden.lower() in tex_nocomment.lower():
            errors.append(f"Forbidden identifying string '{forbidden}' in paper/main.tex")
    if strict_ecco and "Figure 3 placeholder" in tex and not (ROOT / "paper" / "figures" / "fig3_ecco_natl_rapid.pdf").exists():
        errors.append("Figure 3 PDF missing for main.tex")

    # 5. Compiled PDF exact 8-page main body + log audit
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

    if log_p.exists():
        log_txt = log_p.read_text(encoding="utf-8", errors="replace")
        if "There were undefined citations" in log_txt or "There were undefined references" in log_txt:
            errors.append("Undefined citations or references in paper/main.log")
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt):
            pt = float(m.group(1))
            if pt > 2.0:
                errors.append(f"Overfull \\hbox ({pt:.2f}pt > 2.0pt) in paper/main.log")

    if errors:
        print("AUDIT FAILED:")
        for e in errors:
            print("  -", e)
        return False
    print(f"AUDIT PASSED (strict_ecco={strict_ecco}): zero drift, 5/5 fp64 theorems, 6/6 table parity, exact 8-page main body, clean log!")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-ecco", action="store_true")
    args = ap.parse_args()
    ok = audit(strict_ecco=args.strict_ecco)
    sys.exit(0 if ok else 1)
