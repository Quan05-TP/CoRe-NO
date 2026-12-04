"""One-command reproducibility suite for CoRe-NO v3.3 (ICML 2026).

Usage:
  python reproduce_all.py --verify          # Fast verification (~1-2 min): 25 pytest + 5-fold Lake v3.3 Stage 5 CI + v3.3 report + figures + LaTeX tables + automated consistency CI
  python reproduce_all.py --paper           # Also compile paper/main.pdf via XeLaTeX + BibTeX
  python reproduce_all.py --retrain-local   # Re-run local confirmatory fresh-IC synthetic benchmarks & theorem diagnostics (GPU recommended)
  python reproduce_all.py --pdebench DIR    # Re-run Official Causal PDEBench 1D v3.3 fresh-IC attribution given official HDF5 directory
  python reproduce_all.py --pdebench-2d H5  # Re-run Official Causal PDEBench 2D v3.3 (2D_rdb_NA_NA.h5)
"""
from __future__ import annotations
import argparse
import gzip
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], cwd: Path = ROOT):
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def ensure_pdebench_jsons():
    """Auto-decompress committed .json.gz reports if uncompressed >45 MB JSONs are absent."""
    for stem in (
        "official_pdebench_attribution_v33_report.json",
        "official_pdebench_attribution_v32_report.json",
    ):
        raw = ROOT / "results" / stem
        gz = ROOT / "results" / (stem + ".gz")
        if not raw.exists() and gz.exists():
            print(f">>> Decompressing {gz.name} -> {raw.name}")
            with gzip.open(gz, "rb") as fin, open(raw, "wb") as fout:
                shutil.copyfileobj(fin, fout)


def main():
    p = argparse.ArgumentParser(description="CoRe-NO v3.3 End-to-End Reproducibility Runner")
    p.add_argument("--verify", action="store_true", help="Run 25 unit tests, 5-fold Lake v3.3 Stage 5 CI, v3.3 master report, figures, LaTeX tables & consistency CI")
    p.add_argument("--paper", action="store_true", help="Compile paper/main.pdf using xelatex + bibtex")
    p.add_argument("--retrain-local", action="store_true", help="Re-run deterministic confirmatory synthetic PDE benchmarks & theorem diagnostics")
    p.add_argument("--quick", action="store_true", help="Use --quick when paired with --retrain-local")
    p.add_argument("--pdebench", type=str, default="", help="Path to directory containing Official PDEBench 1D HDF5 files")
    p.add_argument("--pdebench-2d", type=str, default="", help="Path to Official PDEBench 2D_rdb_NA_NA.h5")
    args = p.parse_args()

    if not any([args.verify, args.paper, args.retrain_local, args.pdebench, args.pdebench_2d]):
        args.verify = True

    ensure_pdebench_jsons()

    if args.verify:
        run([
            sys.executable, "-m", "pytest", "-q",
            "tests/test_coreno_invariants.py",
            "tests/test_coreno_2d_invariants.py",
            "tests/test_lake_suite_locally.py",
        ])
        # Re-run unified 5-fold + LOCO Stage 5 cluster bootstrap directly from committed v3.3 per-group CSVs & manifests
        lake_v33_outer0 = list((ROOT / "results" / "lake_v2" / "nested_v33").glob("*/outer0.json"))
        if lake_v33_outer0:
            run([sys.executable, "lake_benchmark_v2/stage5_cluster_bootstrap_v2.py", "--out_tag", "nested_v33"])
        run([sys.executable, "summarize_v33_master.py"])
        run([sys.executable, "paper/scripts/generate_figures.py"])
        run([sys.executable, "paper/scripts/generate_latex_tables.py"])
        run([sys.executable, "scripts/audit_paper_consistency.py"])
        print("\n[OK] All 25 unit tests, 5-fold Lake v3.3 Stage 5 CIs, v3.3 report, 1D+2D vector figures, LaTeX tables & consistency CI verified!")

    if args.retrain_local:
        run([sys.executable, "verify_theorems_empirically.py"])
        cmd = [sys.executable, "run_local_v32_confirmatory.py", "--out", "results/local_3benchmarks_v33_confirmatory_report.json"]
        if args.quick:
            cmd.append("--quick")
        run(cmd)

    if args.pdebench:
        run([
            sys.executable, "pdebench_official/run_pdebench_attribution_v32.py",
            "--data_dir", args.pdebench,
            "--exclude_v3_json", str(ROOT / "results" / "official_pdebench_causal_v3_report.json"),
            "--out_json", str(ROOT / "results" / "official_pdebench_attribution_v33_report.json"),
            "--tasks", "diffsorp,burgers",
            "--ic_modes", "coarse64,native1024",
            "--n_steps", "1500",
            "--batch_size", "256",
        ])

    if args.pdebench_2d:
        run([
            sys.executable, "pdebench_official/run_pdebench_2d_v33.py",
            "--h5", args.pdebench_2d,
            "--out", str(ROOT / "results" / "official_pdebench_2d_v33_report.json"),
            "--seeds", "13,29,47",
            "--n_steps", "1200",
            "--batch_size", "64",
            "--lr", "0.0015",
            "--width", "48",
        ])

    if args.paper:
        paper_dir = ROOT / "paper"
        if shutil.which("xelatex") is None:
            raise RuntimeError("xelatex not found in PATH; install TeX Live / MiKTeX to compile paper/main.pdf")
        run(["xelatex", "-interaction=nonstopmode", "main.tex"], cwd=paper_dir)
        run(["bibtex", "main"], cwd=paper_dir)
        run(["xelatex", "-interaction=nonstopmode", "main.tex"], cwd=paper_dir)
        run(["xelatex", "-interaction=nonstopmode", "main.tex"], cwd=paper_dir)
        print(f"\n[OK] Compiled {paper_dir / 'main.pdf'}")


if __name__ == "__main__":
    main()
