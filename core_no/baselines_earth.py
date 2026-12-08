"""Geometry-Matched External Architectural Baselines on ConservativeMesh (FluxGNN & Transolver).

Provides fair external baseline architectures on S^2 SWE and ECCO v4r4:
  - MeshFluxGNN: orientation-covariant conservative message-passing GNN predicting antisymmetric
    face fluxes directly on mesh edges (inspired by FluxGNN, ICML 2024), with Zalesak FCT on Phi.
  - SphericalTransolver: Physics-Attention neural operator on S^2 using 3D unit-sphere coordinates
    (cos(lat)cos(lon), cos(lat)sin(lon), sin(lat)) and M learned physical slices (Transolver, ICML 2024).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from core_no.models_earth import MultiChannelCovariantFluxHead
from core_no.subspace_flux import ConservativeMesh, zalesak_box_limit_mesh


class MeshFluxGNN(nn.Module):
    """Conservative antisymmetric face-flux message-passing GNN on any ConservativeMesh."""

    def __init__(
        self,
        nlat: int,
        nlon: int,
        mesh: ConservativeMesh,
        hidden_dim: int = 96,
        num_layers: int = 4,
        phi_min_phys: float = 1000.0,
        norm_mean: Optional[torch.Tensor] = None,
        norm_std: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.nlat = int(nlat)
        self.nlon = int(nlon)
        self.mesh = mesh
        self.hidden_dim = int(hidden_dim)
        self.phi_min_phys = float(phi_min_phys)

        m0 = torch.tensor([98061.6, 0.0, 0.0], dtype=torch.float32) if norm_mean is None else norm_mean.float()
        s0 = torch.tensor([1000.0, 1e-5, 1e-5], dtype=torch.float32) if norm_std is None else norm_std.float()
        self.register_buffer("norm_mean", m0.view(1, 3, 1, 1))
        self.register_buffer("norm_std", s0.view(1, 3, 1, 1))

        # 3 state channels + 3 unit-sphere Cartesian coords (x, y, z)
        self.node_in = nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.edge_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
            for _ in range(num_layers)
        ])
        self.node_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.flux_head = MultiChannelCovariantFluxHead(feat_dim=hidden_dim, out_ch=3, hidden_dim=hidden_dim, n_cov=4)

    def sync_mesh_device(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.mesh = self.mesh.to(device=device, dtype=dtype)

    def forward(self, u_phys: torch.Tensor, return_aux: bool = False):
        B, C, H, W = u_phys.shape
        N_v = H * W
        dev, dt = u_phys.device, u_phys.dtype
        if self.mesh.w.device != dev or self.mesh.w.dtype != dt:
            self.sync_mesh_device(dev, dt)

        u_norm = (u_phys - self.norm_mean) / self.norm_std
        lat = self.mesh.cell_coords[:, 0]
        lon = self.mesh.cell_coords[:, 1]
        xyz = torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon), torch.sin(lat)], dim=-1)
        xyz_b = xyz.unsqueeze(0).expand(B, -1, -1)
        u_flat = u_norm.reshape(B, C, N_v).transpose(1, 2)  # [B, N_v, 3]
        h = self.node_in(torch.cat([u_flat, xyz_b], dim=-1))

        u_i, v_i = self.mesh.u_idx, self.mesh.v_idx
        v_exp = v_i.view(1, -1, 1).expand(B, -1, self.hidden_dim)
        u_exp = u_i.view(1, -1, 1).expand(B, -1, self.hidden_dim)
        deg = torch.zeros((N_v,), device=dev, dtype=dt)
        ones = torch.ones(self.mesh.n_e, device=dev, dtype=dt)
        deg.scatter_add_(0, u_i, ones)
        deg.scatter_add_(0, v_i, ones)
        inv_deg = (1.0 / deg.clamp_min(1.0)).view(1, N_v, 1)

        for e_mlp, n_mlp, ln in zip(self.edge_mlps, self.node_mlps, self.norms):
            hu = h[:, u_i, :]
            hv = h[:, v_i, :]
            # Symmetric orientation-invariant edge message!
            msg = e_mlp(torch.cat([0.5 * (hu + hv), (hv - hu).abs()], dim=-1))
            agg = torch.zeros_like(h)
            agg.scatter_add_(1, v_exp, msg)
            agg.scatter_add_(1, u_exp, msg)
            agg = agg * inv_deg
            h = ln(h + n_mlp(torch.cat([h, agg], dim=-1)))

        j_flux = self.flux_head(h, self.mesh)  # [B, 3, N_e]
        du = self.mesh.div_B(j_flux.reshape(B * C, -1)).view(B, C, N_v)
        u_next_flat = u_norm.reshape(B, C, N_v) + du
        phi_min_norm = (self.phi_min_phys - float(self.norm_mean[0, 0, 0, 0].item())) / float(self.norm_std[0, 0, 0, 0].item())
        phi_lim, j_phi_lim, alpha_e = zalesak_box_limit_mesh(
            u_norm[:, 0].reshape(B, N_v), j_flux[:, 0, :], self.mesh, u_min=phi_min_norm
        )
        u_next_flat = torch.cat([phi_lim.unsqueeze(1), u_next_flat[:, 1:, :]], dim=1)
        u_next_phys = u_next_flat.view(B, C, H, W) * self.norm_std + self.norm_mean
        if return_aux:
            return u_next_phys, {"fct_active_frac": (alpha_e < 1.0 - 1e-6).to(dt).mean()}
        return u_next_phys


class _PhysicsAttentionBlock(nn.Module):
    """Transolver Physics-Attention block with M learnable physical slices."""

    def __init__(self, dim: int, heads: int = 4, n_slices: int = 32):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.hdim = dim // heads
        self.n_slices = n_slices
        self.norm1 = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim)
        self.slice_proj = nn.Linear(self.hdim, n_slices)
        self.qkv = nn.Linear(self.hdim, 3 * self.hdim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        B, N, D = x.shape
        h = self.in_proj(self.norm1(x)).view(B, N, self.heads, self.hdim).transpose(1, 2)  # [B, H, N, Dh]
        w_slice = F.softmax(self.slice_proj(h), dim=-1)  # [B, H, N, M]
        w_norm = w_slice / w_slice.sum(dim=2, keepdim=True).clamp_min(1e-6)
        tok = torch.einsum("bhnm,bhnd->bhmd", w_norm, h)  # [B, H, M, Dh]
        q, k, v = self.qkv(tok).chunk(3, dim=-1)
        attn = F.softmax(torch.einsum("bhmd,bhkd->bhmk", q, k) / math.sqrt(self.hdim), dim=-1)
        tok_out = torch.einsum("bhmk,bhkd->bhmd", attn, v)
        h_out = torch.einsum("bhnm,bhmd->bhnd", w_slice, tok_out).transpose(1, 2).reshape(B, N, D)
        x = x + self.out_proj(h_out)
        x = x + self.mlp(self.norm2(x))
        return x


class SphericalTransolver(nn.Module):
    """Geometry-matched Transolver (ICML 2024) baseline on S^2."""

    def __init__(
        self,
        nlat: int,
        nlon: int,
        mesh: ConservativeMesh,
        embed_dim: int = 96,
        num_layers: int = 4,
        heads: int = 4,
        n_slices: int = 32,
        norm_mean: Optional[torch.Tensor] = None,
        norm_std: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.nlat = int(nlat)
        self.nlon = int(nlon)
        self.mesh = mesh
        m0 = torch.tensor([98061.6, 0.0, 0.0], dtype=torch.float32) if norm_mean is None else norm_mean.float()
        s0 = torch.tensor([1000.0, 1e-5, 1e-5], dtype=torch.float32) if norm_std is None else norm_std.float()
        self.register_buffer("norm_mean", m0.view(1, 3, 1, 1))
        self.register_buffer("norm_std", s0.view(1, 3, 1, 1))
        self.lift = nn.Sequential(nn.Linear(6, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))
        self.blocks = nn.ModuleList([_PhysicsAttentionBlock(embed_dim, heads=heads, n_slices=n_slices) for _ in range(num_layers)])
        self.head = nn.Linear(embed_dim, 3)

    def sync_mesh_device(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.mesh = self.mesh.to(device=device, dtype=dtype)

    def forward(self, u_phys: torch.Tensor, return_aux: bool = False):
        B, C, H, W = u_phys.shape
        N_v = H * W
        dev, dt = u_phys.device, u_phys.dtype
        if self.mesh.w.device != dev or self.mesh.w.dtype != dt:
            self.sync_mesh_device(dev, dt)
        u_norm = (u_phys - self.norm_mean) / self.norm_std
        lat = self.mesh.cell_coords[:, 0]
        lon = self.mesh.cell_coords[:, 1]
        xyz = torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon), torch.sin(lat)], dim=-1)
        u_flat = u_norm.reshape(B, C, N_v).transpose(1, 2)
        x = self.lift(torch.cat([u_flat, xyz.unsqueeze(0).expand(B, -1, -1)], dim=-1))
        for blk in self.blocks:
            x = blk(x)
        delta = self.head(x).transpose(1, 2).view(B, C, H, W)
        u_next = (u_norm + delta) * self.norm_std + self.norm_mean
        if return_aux:
            return u_next, {}
        return u_next
