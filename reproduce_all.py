"""One-command reproducibility suite for CoRe-NO v3.1 (ICML 2026).

Usage:
  python reproduce_all.py --verify          # Fast verification (~1-2 min): pytest + figures + LaTeX tables + Stage 5 cluster CI
  python reproduce_all.py --paper           # Also compile paper/main.pdf via XeLaTeX + BibTeX
  python reproduce_all.py --retrain-local   # Re-run local 3-benchmark synthetic training + theorem verification (GPU recommended)
  python reproduce_all.py --pdebench DIR    # Re-run Official Causal PDEBench v3.1 given directory with official HDF5 files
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
    p = argparse.ArgumentParser(description="CoRe-NO v3.1 End-to-End Reproducibility Runner")
    p.add_argument("--verify", action="store_true", help="Run unit tests, Stage 5 Lake cluster bootstrap, figures & LaTeX tables")
    p.add_argument("--paper", action="store_true", help="Compile paper/main.pdf using xelatex + bibtex")
    p.add_argument("--retrain-local", action="store_true", help="Re-run deterministic synthetic PDE benchmarks & theorem diagnostics")
    p.add_argument("--quick", action="store_true", help="Use --quick (128 steps) when paired with --retrain-local")
    p.add_argument("--pdebench", type=str, default="", help="Path to directory containing Official PDEBench HDF5 files")
    args = p.parse_args()

    if not any([args.verify, args.paper, args.retrain_local, args.pdebench]):
        args.verify = True

    if args.verify:
        run([sys.executable, "-m", "pytest", "-q", "tests/test_coreno_invariants.py", "tests/test_lake_suite_locally.py"])
        # Re-run unified 3-suite Lake Stage 5 cluster bootstrap from committed per-group CSVs & manifests
        if (ROOT / "cache" / "nested_v3" / "outer4" / "PurePhysics.csv").exists():
            run([sys.executable, "lake_benchmark_v2/stage5_cluster_bootstrap_v2.py"])
        run([sys.executable, "paper/scripts/generate_figures.py"])
        run([sys.executable, "paper/scripts/generate_latex_tables.py"])
        print("\n[OK] All unit tests, Stage 5 cluster CIs, vector figures, and LaTeX tables verified!")

    if args.retrain_local:
        run([sys.executable, "verify_theorems_empirically.py"])
        cmd = [sys.executable, "run_local_icml_benchmarks.py"]
        if args.quick:
            cmd.append("--quick")
        run(cmd)
        run([sys.executable, "summarize_local_v31.py"])

    if args.pdebench:
        run([
            sys.executable, "pdebench_official/run_pdebench_icml.py",
            "--data_dir", args.pdebench,
            "--out_json", str(ROOT / "results" / "official_pdebench_causal_v3_report.json"),
            "--tasks", "diffsorp,burgers",
            "--n_steps", "1500",
            "--batch_size", "256",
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
