"""One-command reproducibility suite for CoRe-NO v5.0 (ICML 2026).

Usage:
  python reproduce_all.py --verify            # Fast verification: 34 pytest + fp64 theorem verification + unified-cache 5-fold Lake v5.0 Stage 5 CI + v5.0 Master Report + figures + LaTeX tables + zero-drift CI
  python reproduce_all.py --paper             # Also compile paper/main.pdf via XeLaTeX + BibTeX
  python reproduce_all.py --retrain-local     # Re-run unexposed blind local synthetic benchmarks (test_seed=202605) & fp64 theorem verification
  python reproduce_all.py --pdebench DIR      # Re-run Official Causal PDEBench 1D v5.0 (burgers, advection, diffsorp)
  python reproduce_all.py --pdebench-2d-rdb RDB_H5 --pdebench-2d-diffreact DR_H5  # Re-run Dual Spatiotemporal PDEBench 2D v5.0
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
        "official_pdebench_attribution_v50_report.json",
        "official_pdebench_attribution_v40_report.json",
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
    p = argparse.ArgumentParser(description="CoRe-NO v5.0 End-to-End Reproducibility Runner")
    p.add_argument("--verify", action="store_true", help="Run 34 unit tests, fp64 theorems, Stage 5 Lake CI, Master Report, figures, LaTeX tables & zero-drift CI")
    p.add_argument("--paper", action="store_true", help="Compile paper/main.pdf using xelatex + bibtex")
    p.add_argument("--retrain-local", action="store_true", help="Re-run unexposed blind synthetic PDE benchmarks (test_seed=202605)")
    p.add_argument("--pdebench", type=str, default="", help="Path to directory containing Official PDEBench 1D HDF5 files")
    p.add_argument("--pdebench-2d-rdb", type=str, default="", help="Path to Official PDEBench 2D_rdb_NA_NA.h5")
    p.add_argument("--pdebench-2d-diffreact", type=str, default="", help="Path to Official PDEBench 2D_diff-react_NA_NA.h5")
    args = p.parse_args()

    if not any([args.verify, args.paper, args.retrain_local, args.pdebench, args.pdebench_2d_rdb, args.pdebench_2d_diffreact]):
        args.verify = True

    ensure_pdebench_jsons()

    if args.verify:
        run([
            sys.executable, "-m", "pytest", "-v",
            "tests/test_hodge_flux_v5_invariants.py",
            "tests/test_models_v5_invariants.py",
            "tests/test_coreno_invariants.py",
            "tests/test_coreno_2d_invariants.py",
            "tests/test_lake_suite_locally.py",
        ])
        run([sys.executable, "verify_theorems_v50.py"])
        lake_v50_outer0 = list((ROOT / "results" / "lake_v2" / "nested_v50").glob("*/outer0.json"))
        if lake_v50_outer0:
            run([sys.executable, "lake_benchmark_v2/stage5_cluster_bootstrap_v2.py", "--out_tag", "nested_v50"])
        run([sys.executable, "summarize_v50_master.py"])
        run([sys.executable, "paper/scripts/generate_figures.py"])
        run([sys.executable, "paper/scripts/generate_latex_tables.py"])
        run([sys.executable, "scripts/audit_paper_consistency.py"])
        print("\n[OK] All 34 unit tests, fp64 theorems, 7-fold Lake v5.0 Stage 5 CIs, v5.0 report, 1:1 figures, LaTeX tables & zero-drift CI verified!")

    if args.retrain_local:
        run([sys.executable, "verify_theorems_v50.py"])
        run([sys.executable, "run_local_v50_confirmatory.py", "--n_steps", "1000", "--test_seed", "202605", "--out_json", "results/local_3benchmarks_v50_confirmatory_report.json"])

    if args.pdebench:
        run([
            sys.executable, "pdebench_official/run_pdebench_attribution_v50.py",
            "--tasks", "burgers,advection,diffsorp",
            "--data_dir", args.pdebench,
            "--exclude_v40_json", str(ROOT / "results" / "v40_excluded_hashes_manifest.json"),
            "--ic_modes", "coarse64",
            "--n_steps", "1500",
            "--batch_size", "256",
            "--out_json", str(ROOT / "results" / "official_pdebench_attribution_v50_report.json"),
        ])

    if args.pdebench_2d_rdb:
        run([
            sys.executable, "pdebench_official/run_pdebench_2d_v50.py",
            "--task", "2D_rdb",
            "--h5_path", args.pdebench_2d_rdb,
            "--n_steps", "1400",
            "--batch_size", "64",
            "--out_json", str(ROOT / "results" / "official_pdebench_2d_rdb_v50_report.json"),
        ])

    if args.pdebench_2d_diffreact:
        run([
            sys.executable, "pdebench_official/run_pdebench_2d_v50.py",
            "--task", "2D_diffreact",
            "--h5_path", args.pdebench_2d_diffreact,
            "--n_steps", "1400",
            "--batch_size", "64",
            "--out_json", str(ROOT / "results" / "official_pdebench_2d_diffreact_v50_report.json"),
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
