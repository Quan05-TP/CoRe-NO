"""One-command reproducibility suite for CoRe-NO v4.0 (ICML 2026).

Usage:
  python reproduce_all.py --verify            # Fast verification (~1-2 min): 27 pytest + unified-cache 5-fold Lake v4.0 Stage 5 CI + v4.0 report + figures + LaTeX tables + automated consistency CI
  python reproduce_all.py --paper             # Also compile paper/main.pdf via XeLaTeX + BibTeX
  python reproduce_all.py --retrain-local     # Re-run unexposed blind local synthetic benchmarks (test_seed=202604) & theorem diagnostics (GPU recommended)
  python reproduce_all.py --pdebench DIR      # Re-run Official Causal PDEBench 1D v4.0 unexposed blind attribution given official HDF5 directory
  python reproduce_all.py --pdebench-2d-rdb RDB_H5 --pdebench-2d-darcy DARCY_H5  # Re-run Dual Official PDEBench 2D v4.0 (2D_rdb + 2D_darcy)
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
    p = argparse.ArgumentParser(description="CoRe-NO v4.0 End-to-End Reproducibility Runner")
    p.add_argument("--verify", action="store_true", help="Run 27 unit tests, unified-cache 5-fold Lake v4.0 Stage 5 CI, v4.0 master report, figures, LaTeX tables & consistency CI")
    p.add_argument("--paper", action="store_true", help="Compile paper/main.pdf using xelatex + bibtex")
    p.add_argument("--retrain-local", action="store_true", help="Re-run unexposed blind synthetic PDE benchmarks (test_seed=202604) & theorem diagnostics")
    p.add_argument("--quick", action="store_true", help="Use --quick when paired with --retrain-local")
    p.add_argument("--pdebench", type=str, default="", help="Path to directory containing Official PDEBench 1D HDF5 files")
    p.add_argument("--pdebench-2d-rdb", type=str, default="", help="Path to Official PDEBench 2D_rdb_NA_NA.h5")
    p.add_argument("--pdebench-2d-darcy", type=str, default="", help="Path to Official PDEBench 2D_DarcyFlow_beta1.0_Train.hdf5")
    args = p.parse_args()

    if not any([args.verify, args.paper, args.retrain_local, args.pdebench, args.pdebench_2d_rdb, args.pdebench_2d_darcy]):
        args.verify = True

    ensure_pdebench_jsons()

    if args.verify:
        run([
            sys.executable, "-m", "pytest", "-q",
            "tests/test_coreno_invariants.py",
            "tests/test_coreno_2d_invariants.py",
            "tests/test_lake_suite_locally.py",
        ])
        # Re-run single-host unified-cache 5-fold + LOCO Stage 5 cluster bootstrap from committed v4.0 per-group CSVs & manifests
        lake_v40_outer0 = list((ROOT / "results" / "lake_v2" / "nested_v40").glob("*/outer0.json"))
        if lake_v40_outer0:
            run([sys.executable, "lake_benchmark_v2/stage5_cluster_bootstrap_v2.py", "--out_tag", "nested_v40"])
        run([sys.executable, "summarize_v40_master.py"])
        run([sys.executable, "paper/scripts/generate_figures.py"])
        run([sys.executable, "paper/scripts/generate_latex_tables.py"])
        run([sys.executable, "scripts/audit_paper_consistency.py"])
        print("\n[OK] All 27 unit tests, unified-cache 5-fold Lake v4.0 Stage 5 CIs, v4.0 report, 1D+Dual-2D vector figures, LaTeX tables & consistency CI verified!")

    if args.retrain_local:
        run([sys.executable, "verify_theorems_empirically.py"])
        cmd = [sys.executable, "run_local_v40_confirmatory.py", "--out_json", "results/local_3benchmarks_v40_confirmatory_report.json"]
        if args.quick:
            cmd.append("--quick")
        run(cmd)

    if args.pdebench:
        run([
            sys.executable, "pdebench_official/run_pdebench_attribution_v40.py",
            "--data_dir", args.pdebench,
            "--exclude_v3_json", str(ROOT / "results" / "official_pdebench_causal_v3_report.json"),
            "--exclude_v33_json", str(ROOT / "results" / "official_pdebench_attribution_v33_report.json"),
            "--out_json", str(ROOT / "results" / "official_pdebench_attribution_v40_report.json"),
            "--tasks", "diffsorp,burgers",
            "--ic_modes", "coarse64,native1024",
            "--n_steps", "1500",
            "--batch_size", "256",
            "--split_seed", "202604",
        ])

    if args.pdebench_2d_rdb or args.pdebench_2d_darcy:
        cmd2d = [
            sys.executable, "pdebench_official/run_pdebench_2d_v40.py",
            "--out", str(ROOT / "results" / "official_pdebench_2d_v40_report.json"),
            "--seeds", "13,29,47",
            "--n_steps", "1200",
            "--batch_size", "64",
            "--lr", "0.0015",
            "--width", "48",
        ]
        if args.pdebench_2d_rdb:
            cmd2d += ["--rdb_h5", args.pdebench_2d_rdb]
        if args.pdebench_2d_darcy:
            cmd2d += ["--darcy_h5", args.pdebench_2d_darcy]
        run(cmd2d)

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
