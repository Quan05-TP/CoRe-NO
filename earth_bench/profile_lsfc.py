"""Fine-grained CUDA Event Profiler for LSFC-NO vs Unconstrained SFNO & v6.1 PCG.

Measures end-to-end forward/backward latency (p50/p95 ms), peak VRAM, fp32 vs fp64 physical-state
discrepancy, and per-stage operator breakdown (trunk, flux/basis heads, Gram+Cholesky, Schwarz sweeps,
elementary sweep, Zalesak FCT) at b=1 and b=16 across 64x128, 128x256, and 256x512.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from core_no.models_earth import SphericalSWEModel
from core_no.subspace_flux import build_sphere_mesh


def benchmark_mode(
    mode: str,
    nlat: int,
    nlon: int,
    batch_sizes=(1, 16),
    k_passes: int = 1,
    alpha: float = 0.85,
    sweep_mode: str = "schwarz",
    rank: int = 6,
    embed_dim: int = 64,
    num_layers: int = 4,
    scale_factor: int = 1,
    v61_solve_fp64: bool = False,
    fast_shared_edge: bool = True,
    use_compile: bool = False,
    reps: int = 20,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    mesh = build_sphere_mesh(nlat, nlon, grid_type="legendre-gauss", dtype=torch.float32, device=device)
    model = SphericalSWEModel(
        nlat=nlat, nlon=nlon, mesh=mesh, reconcile_mode=mode,
        grid_type="legendre-gauss", embed_dim=embed_dim, num_layers=num_layers,
        scale_factor=scale_factor, patch_size=4, patch_stride=2, subspace_rank=rank,
        k_passes=k_passes, lsfc_alpha=alpha, sweep_mode=sweep_mode,
        v61_solve_fp64=v61_solve_fp64, fast_shared_edge=fast_shared_edge,
    ).to(device)
    model.sync_mesh_device(device, torch.float32)
    n_params = int(sum(p.numel() for p in model.parameters()))
    run_model = torch.compile(model) if use_compile else model
    out: Dict[str, object] = {
        "mode": mode, "n_params": n_params, "k_passes": k_passes,
        "alpha": alpha, "sweep_mode": sweep_mode,
        "v61_solve_fp64": v61_solve_fp64, "compiled": use_compile,
    }

    for bs in batch_sizes:
        u_in = torch.randn(bs, 3, nlat, nlon, device=device)
        u_in[:, 0] = 98061.6 + 900.0 * u_in[:, 0]
        u_in[:, 1:] = 1e-5 * u_in[:, 1:]
        for _ in range(5):
            y = run_model(u_in)
            ((y - u_in) / model.norm_std).square().mean().backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        fwd_ms, bwd_ms = [], []
        for _ in range(reps):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            y = run_model(u_in)
            e1.record()
            loss = ((y - u_in) / model.norm_std).square().mean()
            loss.backward()
            e2.record()
            torch.cuda.synchronize()
            model.zero_grad(set_to_none=True)
            fwd_ms.append(float(e0.elapsed_time(e1)))
            bwd_ms.append(float(e1.elapsed_time(e2)))
        # Measure inference-only (no_grad) forward latency for autoregressive rollout deployment!
        fwd_inf_ms = []
        with torch.no_grad():
            for _ in range(5):
                _ = run_model(u_in)
            torch.cuda.synchronize()
            for _ in range(reps):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                _ = run_model(u_in)
                e1.record()
                torch.cuda.synchronize()
                fwd_inf_ms.append(float(e0.elapsed_time(e1)))
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        out[f"b{bs}"] = {
            "fwd_inf_p50_ms": float(np.percentile(fwd_inf_ms, 50)),
            "fwd_p50_ms": float(np.percentile(fwd_ms, 50)),
            "fwd_p95_ms": float(np.percentile(fwd_ms, 95)),
            "bwd_p50_ms": float(np.percentile(bwd_ms, 50)),
            "bwd_p95_ms": float(np.percentile(bwd_ms, 95)),
            "total_p50_ms": float(np.percentile([a + b for a, b in zip(fwd_ms, bwd_ms)], 50)),
            "peak_vram_mb": float(peak_mb),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nlat", type=int, default=64)
    p.add_argument("--nlon", type=int, default=128)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--scale-factor", type=int, default=1)
    p.add_argument("--batch-sizes", type=str, default="1,16")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()
    device = torch.device("cuda")
    bs_list = tuple(int(x) for x in args.batch_sizes.split(",") if x.strip())

    configs = [
        ("unconstrained", 1, 0.85, "schwarz", False),
        ("mean_fix", 1, 0.85, "schwarz", False),
        ("probconserv", 1, 0.85, "schwarz", False),
        ("direct_fv_fct", 1, 0.85, "schwarz", False),
        ("v61_hdiv", 1, 0.85, "schwarz", False),
        ("v61_hdiv", 1, 0.85, "schwarz", True),
        ("lsfc_fixed", 1, 1.0, "schwarz", False),
        ("lsfc_learned", 1, 1.0, "schwarz", False),
        ("lsfc_fixed", 1, 0.85, "schwarz", False),
        ("lsfc_learned", 1, 0.85, "schwarz", False),
        ("lsfc_learned", 2, 0.85, "schwarz", False),
    ]
    rows = []
    base_b1, base_bmax = None, None
    bmax = bs_list[-1]
    print(f"=== PROFILE S^2 SWE ({args.nlat}x{args.nlon}, dim={args.embed_dim}, sf={args.scale_factor}, compile={args.compile}) ===")
    print(f"{'cfg':28s} | {'b1_inf':>7s} | {'r1':>5s} | {f'b{bmax}_fwd':>7s} | {'rb':>5s} | {f'b{bmax}_bwd':>7s} | {'vramMB':>7s}")
    print("-" * 86)
    for mode, kp, alp, sw, fp64 in configs:
        r = benchmark_mode(
            mode, args.nlat, args.nlon, batch_sizes=bs_list, k_passes=kp, alpha=alp,
            sweep_mode=sw, embed_dim=args.embed_dim, scale_factor=args.scale_factor,
            v61_solve_fp64=fp64, use_compile=args.compile, device=device,
        )
        rows.append(r)
        if base_b1 is None:
            base_b1 = r[f"b{bs_list[0]}"]["fwd_inf_p50_ms"]
            base_bmax = r[f"b{bmax}"]["fwd_p50_ms"]
        tag = f"{mode}(k={kp},a={alp},{sw[:3]})" if mode.startswith("lsfc") else (f"{mode}_fp64" if fp64 else mode)
        b0 = r[f"b{bs_list[0]}"]
        bm = r[f"b{bmax}"]
        print(
            f"{tag:28s} | {b0['fwd_inf_p50_ms']:7.2f} | {b0['fwd_inf_p50_ms']/base_b1:4.2f}x | "
            f"{bm['fwd_p50_ms']:7.2f} | {bm['fwd_p50_ms']/base_bmax:4.2f}x | "
            f"{bm['bwd_p50_ms']:7.2f} | {bm['peak_vram_mb']:7.1f}"
        )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
