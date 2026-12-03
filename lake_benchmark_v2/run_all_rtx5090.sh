#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
"$PYTHON" -u tests/test_coreno_invariants.py
"$PYTHON" -u tests/test_lake_suite_locally.py

NESTED=()
if [[ "${1:-}" == "--full_nested" ]]; then NESTED+=(--full_nested); shift; fi
# Remaining options configure the same gate in all training/evaluation stages.
echo "[2/5] Running Stage 1 v3 (40-step Converged Cross-Fitted PDE-v5 vs Classical PDE)..."
"$PYTHON" -u lake_benchmark_v2/stage1_pde_cf_v2.py "${NESTED[@]}"

echo "[3/5] Running Stage 4 v3 (100% Fair Coordinate-Free 3-Seed LOCO-Europe, LOCO-SouthHem & Compat-1125)..."
"$PYTHON" -u lake_benchmark_v2/stage4_loco_fair_v2.py "$@"

echo "[4/5] Running Stages 2 & 3 v3 (100% Fair 3-Seed x 10.24M-Draw CoRe-NO + All Baselines + Ablations)..."
"$PYTHON" -u lake_benchmark_v2/stage2_3_fair_all_models_v2.py "${NESTED[@]}" "$@"

echo "[5/5] Running Stage 5 v3 (2.5-deg Weather-Cell Cluster Bootstrap Audit)..."
"$PYTHON" -u lake_benchmark_v2/stage5_cluster_bootstrap_v2.py "$@"

echo "=== ALL GLOBALLAKEBENCH-13K V3 ICML EXPERIMENTS COMPLETED SUCCESSFULLY ==="
