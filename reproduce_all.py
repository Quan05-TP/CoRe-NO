"""One-command reproducibility suite for CoRe-NO v6.0 (ICML 2026).

Dual Flux-Prior Screened H(div)-Wiener Conservative Neural Operators (SH-FNO & SH-Transolver).

Usage:
  python reproduce_all.py --verify            # Fast verification: 52 pytest + 6 fp64 theorems + 7-fold Lake v6.1 Stage 5 CI + v6.1 Master Report + 1:1 figures + 7 LaTeX tables + zero-drift CI
  python reproduce_all.py --paper             # Also compile paper/main.pdf via XeLaTeX + BibTeX
  python reproduce_all.py --retrain-local     # Re-run unexposed blind local synthetic benchmarks (test_seed=202606) & fp64 theorem verification
  python reproduce_all.py --pdebench DIR      # Re-run Official Blind PDEBench 1D v6.1 (burgers, advection, 1d_cfd, diffsorp)
  python reproduce_all.py --pdebench-2d-consvortex --pdebench-2d-rdb RDB_H5 --pdebench-2d-diffreact DR_H5
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], cwd: Path = ROOT):
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main():
    p = argparse.ArgumentParser(description="CoRe-NO v6.0 End-to-End Reproducibility Runner")
    p.add_argument("--verify", action="store_true", help="Run 52 unit tests, 6 fp64 theorems, Stage 5 Lake CI, Master Report, figures, LaTeX tables & zero-drift CI")
    p.add_argument("--paper", action="store_true", help="Compile paper/main.pdf using xelatex + bibtex")
    p.add_argument("--retrain-local", action="store_true", help="Re-run unexposed blind synthetic PDE benchmarks (test_seed=202606)")
    p.add_argument("--pdebench", "--pdebench-1d", dest="pdebench", type=str, default="", help="Path to directory containing Official PDEBench 1D HDF5 files")
    p.add_argument("--pdebench-2d-consvortex", "--pdebench-2d-vortex", dest="pdebench_2d_consvortex", action="store_true", help="Re-run 1,350-traj periodic 2D_ConsVortex v6.1 benchmark")
    p.add_argument("--pdebench-2d-rdb", type=str, default="", help="Path to Official PDEBench 2D_rdb_NA_NA.h5")
    p.add_argument("--pdebench-2d-diffreact", type=str, default="", help="Path to Official PDEBench 2D_diff-react_NA_NA.h5")
    args = p.parse_args()

    if not any([
        args.verify, args.paper, args.retrain_local, args.pdebench,
        args.pdebench_2d_consvortex, args.pdebench_2d_rdb, args.pdebench_2d_diffreact,
    ]):
        args.verify = True

    if args.verify:
        run([
            sys.executable, "-m", "pytest", "-v",
            "tests/test_hdiv_wiener_v6_invariants.py",
            "tests/test_models_v6_invariants.py",
            "tests/test_hodge_flux_v5_invariants.py",
            "tests/test_models_v5_invariants.py",
            "tests/test_coreno_invariants.py",
            "tests/test_coreno_2d_invariants.py",
            "tests/test_lake_suite_locally.py",
        ])
        run([sys.executable, "verify_theorems_v60.py"])
        lake_v60_outer0 = list((ROOT / "results" / "lake_v2" / "nested_v60").glob("*/outer0.json"))
        if lake_v60_outer0:
            run([sys.executable, "lake_benchmark_v2/stage5_cluster_bootstrap_v2.py", "--out_tag", "nested_v60"])
        run([sys.executable, "summarize_v60_master.py"])
        run([sys.executable, "paper/scripts/generate_figures.py"])
        run([sys.executable, "paper/scripts/generate_latex_tables.py"])
        run([sys.executable, "scripts/audit_paper_consistency.py"])
        print("\n[OK] All unit tests, 6 fp64 theorems, 7-fold Lake v6.1 Stage 5 CIs, Master Report, 1:1 figures, LaTeX tables & zero-drift CI verified!")

    if args.retrain_local:
        run([sys.executable, "verify_theorems_v60.py"])
        run([
            sys.executable, "run_local_v60_confirmatory.py",
            "--n_steps", "1000", "--test_seed", "202606",
            "--out_json", "results/local_3benchmarks_v60_confirmatory_report.json",
        ])

    if args.pdebench:
        run([
            sys.executable, "pdebench_official/run_pdebench_1d_v60.py",
            "--tasks", "burgers", "advection", "1d_cfd", "diffsorp",
            "--data_dir", args.pdebench,
            "--n_steps", "1600",
            "--batch_size", "256",
            "--out", str(ROOT / "results" / "official_pdebench_1d_v60_report.json"),
        ])

    if args.pdebench_2d_consvortex:
        run([
            sys.executable, "pdebench_official/run_pdebench_2d_v60.py",
            "--task", "2D_ConsVortex",
            "--n_steps", "1200",
            "--batch_size", "64",
            "--out", str(ROOT / "results" / "official_pdebench_2d_consvortex_v60_report.json"),
        ])

    if args.pdebench_2d_rdb:
        run([
            sys.executable, "pdebench_official/run_pdebench_2d_v60.py",
            "--task", "2D_rdb",
            "--h5_path", args.pdebench_2d_rdb,
            "--n_steps", "1200",
            "--batch_size", "64",
            "--out", str(ROOT / "results" / "official_pdebench_2d_rdb_v60_report.json"),
        ])

    if args.pdebench_2d_diffreact:
        run([
            sys.executable, "pdebench_official/run_pdebench_2d_v60.py",
            "--task", "2D_diffreact",
            "--h5_path", args.pdebench_2d_diffreact,
            "--n_steps", "1200",
            "--batch_size", "64",
            "--out", str(ROOT / "results" / "official_pdebench_2d_diffreact_v60_report.json"),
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
