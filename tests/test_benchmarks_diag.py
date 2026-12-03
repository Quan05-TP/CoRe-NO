"""Diagnostic check for all 3 general PDE benchmarks (regime balance, front sharpness, physics prior accuracy)."""
import sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import (
    build_benchmark1_convdiff,
    build_benchmark2_stefan,
    build_benchmark3_burgers,
    evaluate_pde_predictions,
)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for fn in (build_benchmark1_convdiff, build_benchmark2_stefan, build_benchmark3_burgers):
    t0 = time.time()
    ds = fn(device=dev)
    meta = ds["meta"]
    print(f"\n=== {meta['name']} ({time.time()-t0:.1f}s) ===")
    for sp in ("train", "test_id", "test_ood"):
        d = ds[sp]
        u_t = d["u_true"]
        u_p = d["phys_grid"][:, :, :, 0]
        m, _ = evaluate_pde_predictions(u_p, u_t, meta["osc_collapse_thr"], meta["osc_struct_thr"], meta["inv_check"])
        frac_str = float(d["is_struct"].mean()) * 100
        frac_col = float(d["is_collapse"].mean()) * 100
        frac_tr = float(d["is_trans"].mean()) * 100
        osc_med = float(np.median(d["osc"]))
        print(f"  {sp:8s}: shape={u_t.shape} | struct={frac_str:4.1f}% col={frac_col:4.1f}% trans={frac_tr:4.1f}% med_osc={osc_med:.2f} | PurePhys RMSE={m['rmse']:.4f} FrontMAE={m['front_mae']:.4f} ColF1={m['collapse_F1']:.3f} EvF1={m['event_F1']:.3f}")
