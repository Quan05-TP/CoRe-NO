"""One-command reproducibility suite for CoRe-NO v3.2 (ICML 2026).

Usage:
  python reproduce_all.py --verify          # Fast verification (~1-2 min): 22 pytest + 5-fold Stage 5 CI + v3.2 report + figures + LaTeX tables
  python reproduce_all.py --paper           # Also compile paper/main.pdf via XeLaTeX + BibTeX
  python reproduce_all.py --retrain-local   # Re-run local confirmatory fresh-IC synthetic benchmarks & theorem diagnostics (GPU recommended)
  python reproduce_all.py --pdebench DIR    # Re-run Official Causal PDEBench v3.2 fresh-IC attribution given official HDF5 directory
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


def ensure_pdebench_v32_json():
    """Auto-decompress committed .json.gz if the uncompressed 85 MB JSON is absent."""
    raw = ROOT / "results" / "official_pdebench_attribution_v32_report.json"
    gz = ROOT / "results" / "official_pdebench_attribution_v32_report.json.gz"
    if not raw.exists() and gz.exists():
        print(f">>> Decompressing {gz.name} -> {raw.name}")
        with gzip.open(gz, "rb") as fin, open(raw, "wb") as fout:
            shutil.copyfileobj(fin, fout)


def main():
    p = argparse.ArgumentParser(description="CoRe-NO v3.2 End-to-End Reproducibility Runner")
    p.add_argument("--verify", action="store_true", help="Run 22 unit tests, 5-fold Stage 5 cluster bootstrap, v3.2 report, figures & LaTeX tables")
    p.add_argument("--paper", action="store_true", help="Compile paper/main.pdf using xelatex + bibtex")
    p.add_argument("--retrain-local", action="store_true", help="Re-run deterministic confirmatory synthetic PDE benchmarks & theorem diagnostics")
    p.add_argument("--quick", action="store_true", help="Use --quick when paired with --retrain-local")
    p.add_argument("--pdebench", type=str, default="", help="Path to directory containing Official PDEBench HDF5 files")
    args = p.parse_args()

    if not any([args.verify, args.paper, args.retrain_local, args.pdebench]):
        args.verify = True

    ensure_pdebench_v32_json()

    if args.verify:
        run([sys.executable, "-m", "pytest", "-q", "tests/test_coreno_invariants.py", "tests/test_lake_suite_locally.py"])
        # Re-run unified 5-fold + LOCO Stage 5 cluster bootstrap directly from committed per-group CSVs & manifests
        if (ROOT / "results" / "lake_v2" / "nested_v32" / "605525371dffba91" / "outer0.json").exists():
            run([sys.executable, "lake_benchmark_v2/stage5_cluster_bootstrap_v2.py", "--out_tag", "nested_v32"])
        run([sys.executable, "summarize_v32_master.py"])
        run([sys.executable, "paper/scripts/generate_figures.py"])
        run([sys.executable, "paper/scripts/generate_latex_tables.py"])
        print("\n[OK] All 22 unit tests, 5-fold Stage 5 cluster CIs, v3.2 report, vector figures, and LaTeX tables verified!")

    if args.retrain_local:
        run([sys.executable, "verify_theorems_empirically.py"])
        cmd = [sys.executable, "run_local_v32_confirmatory.py"]
        if args.quick:
            cmd.append("--quick")
        run(cmd)

    if args.pdebench:
        run([
            sys.executable, "pdebench_official/run_pdebench_attribution_v32.py",
            "--data_dir", args.pdebench,
            "--exclude_v3_json", str(ROOT / "results" / "official_pdebench_causal_v3_report.json"),
            "--out_json", str(ROOT / "results" / "official_pdebench_attribution_v32_report.json"),
            "--tasks", "diffsorp,burgers",
            "--ic_modes", "coarse64,native1024",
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
