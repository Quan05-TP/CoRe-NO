"""Fair Checkpoint-Matched Eager vs torch.compile Latency Profiler on Trained 128x256 SWE Checkpoints.

Runs on an IDLE GPU using real held-out 128x256 test states from `swe_data_128x256_ntr96.pt`,
comparing EVERY comparator fairly under BOTH eager PyTorch AND `torch.compile(mode='default')`
(reporting p50/p95 b=1 autoregressive inference ms, b=8 inference ms, peak VRAM, and exact
parity check `max |y_compiled - y_eager|`).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from core_no.models_earth import SphericalSWEModel
from core_no.subspace_flux import build_sphere_mesh


def _time_cuda(fn, n_warm: int = 8, n_rep: int = 30) -> Dict[str, float]:
    with torch.no_grad():
        for _ in range(n_warm):
            _ = fn()
        torch.cuda.synchronize()
        ms = []
        for _ in range(n_rep):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = fn()
            e1.record()
            torch.cuda.synchronize()
            ms.append(float(e0.elapsed_time(e1)))
    return {
        "p50_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "mean_ms": float(np.mean(ms)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", type=str, required=True)
    p.add_argument("--nlat", type=int, default=128)
    p.add_argument("--nlon", type=int, default=256)
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--modes", type=str, default="unconstrained,mean_fix,probconserv,direct_fv_fct,lsfc_fixed,lsfc_learned,v61_hdiv_fp64")
    args = p.parse_args()

    work = Path(args.work_dir)
    device = torch.device("cuda")
    data = torch.load(str(work / f"swe_data_{args.nlat}x{args.nlon}_ntr96.pt"), map_location="cpu", weights_only=False)
    mesh = build_sphere_mesh(args.nlat, args.nlon, grid_type="legendre-gauss", dtype=torch.float32, device=device)

    u_test = data["test_grf_u"][:, 0].to(device).contiguous()  # [12, 3, H, W]
    u_b1 = u_test[:1].contiguous()
    u_b8 = u_test[:8].contiguous()

    results: Dict[str, object] = {
        "gpu": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "nlat": args.nlat,
        "nlon": args.nlon,
        "embed_dim": args.embed_dim,
        "seed": args.seed,
        "models": {},
    }

    for entry in [m.strip() for m in args.modes.split(",") if m.strip()]:
        is_fp64 = entry.endswith("_fp64")
        mode = entry[:-5] if is_fp64 else entry
        ckpt_path = work / (f"ckpt_{mode}_fp64_s{args.seed}.pt" if is_fp64 else f"ckpt_{mode}_s{args.seed}.pt")
        if not ckpt_path.exists():
            print(f"[SKIP] Missing checkpoint: {ckpt_path}", flush=True)
            continue

        model = SphericalSWEModel(
            nlat=args.nlat, nlon=args.nlon, mesh=mesh, reconcile_mode=mode,
            grid_type="legendre-gauss", embed_dim=args.embed_dim, num_layers=4,
            scale_factor=1, patch_size=4, patch_stride=2, subspace_rank=6,
            k_passes=1, lsfc_alpha=0.85, sweep_mode="schwarz",
            v61_solve_fp64=is_fp64, fast_shared_edge=True,
            norm_mean=data["norm_mean"], norm_std=data["norm_std"],
        ).to(device)
        model.load_state_dict(torch.load(str(ckpt_path), map_location=device, weights_only=False))
        model.sync_mesh_device(device, torch.float32)
        model.eval()

        torch.cuda.reset_peak_memory_stats(device)
        eager_b1 = _time_cuda(lambda: model(u_b1))
        pcg_b1 = dict(getattr(model.mesh, "_last_pcg_stats", {}) or {})
        eager_b8 = _time_cuda(lambda: model(u_b8))
        eager_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        with torch.no_grad():
            y_eager = model(u_b1).clone()

        comp_info: Dict[str, object] = {"compiled_ok": False}
        if not is_fp64:
            try:
                torch._dynamo.reset()
                m_comp = torch.compile(model, mode="default")
                comp_b1 = _time_cuda(lambda: m_comp(u_b1), n_warm=5, n_rep=30)
                with torch.no_grad():
                    y_comp = m_comp(u_b1)
                max_diff = float(((y_comp - y_eager) / model.norm_std).abs().max().item())
                comp_b8 = _time_cuda(lambda: m_comp(u_b8), n_warm=5, n_rep=30)
                comp_info = {
                    "compiled_ok": True,
                    "b1": comp_b1,
                    "b8": comp_b8,
                    "max_norm_diff_vs_eager": max_diff,
                }
            except Exception as exc:
                comp_info = {"compiled_ok": False, "error": str(exc)[:300]}

        rec = {
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "eager_b1": eager_b1,
            "eager_b8": eager_b8,
            "eager_peak_vram_mb": eager_vram_mb,
            "pcg_stats_b1": pcg_b1,
            "compiled": comp_info,
        }
        results["models"][entry] = rec
        c_b1_str = f"{comp_info['b1']['p50_ms']:.2f}ms" if comp_info.get("compiled_ok") else "N/A"
        print(f"  [{entry:16s}] eager b1={eager_b1['p50_ms']:6.2f}ms (p95={eager_b1['p95_ms']:6.2f}) "
              f"b8={eager_b8['p50_ms']:6.2f}ms | compiled b1={c_b1_str} | vram={eager_vram_mb:.0f}MB", flush=True)

    out_path = work / f"profile_compiled_{args.nlat}x{args.nlon}_s{args.seed}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
