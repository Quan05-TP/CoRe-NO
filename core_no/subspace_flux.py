"""Finite-Depth Learned Local Subspace Flux Correction (LSFC-NO) Core.

Operates directly in the joint state-flux Hilbert space of CoRe-NO v6.1 Theorem 4:

    x = (Lambda_loc * r_theta, Lambda_f * J_theta),
    V = { (B J, J) : J in R^{|E|} },
    G = diag(W * Sigma_eff^{-1}, D_s^{-1}),

on ANY weighted discrete cochain mesh G = (V, E, W) (1D, 2D rectangular periodic/Neumann/masked,
S^2 Gauss-Legendre or equiangular sphere, or native ECCO v4r4 LLC90 regional ocean cutout):

  - Oriented coboundary / incidence: (D psi)_e = psi_{v(e)} - psi_{u(e)}
  - Weighted inflow-minus-outflow divergence: B = +W^{-1} D^T on active cells (w_i > 0), 0 on dry cells
  - Arbitrary face reorientation S = diag(+-1): D' = S D, J' = S J, F_a' = S F_a  ==>  B' J' = B J identically.

Given overlapping wet-cell patches {a} with max coordinate overlap c_patch, orientation-covariant
patch flux bases F_a in R^{|E_a| x r_a}, feasible patch columns T_a = (B F_a, F_a), and exact
(or Tikhonov-damped) small-patch G-orthogonal projectors:

    P_a z = T_a (T_a^T G_a T_a + eps I)^{-1} (T_a^T G_a z),

we form the symmetrized finite-range operator:

    H = alpha * (1 / c_patch) * sum_a P_a  +  (1 - alpha) * (1 / c_elem) * sum_e P_e,   alpha in (0, 1],

and apply k fixed passes (k in {1, 2, 4}):

    y_k = [I - (I - H)^k] x.

Exact Finite-Depth Main-Paper Properties (verified for EVERY deployed k >= 1):
  1. Exact Local & Cut Budget: y_k = (B J_k, J_k) in V; for ANY subset U of wet cells,
     sum_{i in U} w_i (B J_k)_i = sum_{e in dU} sigma_{U,e} J_{k,e} to machine precision.
  2. Exact Fixed-Depth G-Energy Contraction: 0 <=_G H <=_G I  ==>  ||y_k||_G <= ||x||_G
     unconditionally for every k >= 1 (including rank-deficient F_a and eps > 0).
  3. Explicit Finite Communication Radius, O(k N r^2) Complexity, & Convergence Rate:
     strictly zero communication beyond k patch hops; for alpha < 1 (full span V),
     ||y_k - P_V^G x||_G <= (1 - lambda_min(H|_V))^k ||P_V^G x||_G.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. EXPLICIT WEIGHTED COCHAIN MESH GEOMETRY
# ==============================================================================

@dataclass
class ConservativeMesh:
    """Explicit primal/dual weighted cochain mesh for conservative flux operators.

    All tensor attributes can be moved to target device/dtype via `.to(device, dtype)`.
    - n_v: number of vertices (grid cells, active + optional masked dry cells)
    - n_e: number of active oriented edges (strictly connecting active cells w_i > 0)
    - w: [n_v] nonnegative cell quadrature weights (w_i = 0 on land/holes)
    - u_idx, v_idx: [n_e] long indices of edge endpoints; (D psi)_e = psi[v] - psi[u]
    - edge_dir: [n_e, 2] unit physical orientation vectors from u to v (flips sign under u <-> v!)
    - cell_coords: [n_v, 2] physical coordinates (e.g. (lat_rad, lon_rad) or (y, x))
    - grid_shape: optional (H, W) tuple for structured 2D / spherical / tile meshes
    - periodic_x, periodic_y: boundary periodicity flags (for structured patch builders)
    - geometry_name: descriptive tag ("sphere_gl", "sphere_eq", "rect_2d", "llc90", "graph")
    """
    n_v: int
    n_e: int
    w: torch.Tensor
    u_idx: torch.Tensor
    v_idx: torch.Tensor
    edge_dir: torch.Tensor
    cell_coords: torch.Tensor
    grid_shape: Optional[Tuple[int, int]] = None
    periodic_x: bool = False
    periodic_y: bool = False
    geometry_name: str = "graph"
    # Precomputed max active vertex degree for elementary edge projector overlap c_elem
    max_vertex_degree: int = 1
    # Exact discrete Riemannian face Hodge star *_1: conductance c_e = (face_length / center_dist) / total_area
    # Strictly positive & orientation-invariant (unchanged under u <-> v!).
    edge_hodge: Optional[torch.Tensor] = None
    # Fast zero-atomic structured sphere operators (ONLY True on canonical unflipped build_sphere_mesh!)
    fast_sphere_ops: bool = False
    # Lazily cached device/dtype-matched geometric invariants (never mutate semantics!)
    _inv_w_active: Optional[torch.Tensor] = None
    _edge_geom_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    _inc_gather_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    _view_cache: Optional[Dict[Tuple[str, str], "ConservativeMesh"]] = None

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> "ConservativeMesh":
        dev = torch.device(device)
        dt = self.w.dtype if dtype is None else dtype
        if self.w.device == dev and self.w.dtype == dt:
            return self
        key = (str(dev), str(dt))
        if self._view_cache is None:
            self._view_cache = {}
        cached = self._view_cache.get(key)
        if cached is not None:
            return cached
        view = ConservativeMesh(
            n_v=self.n_v,
            n_e=self.n_e,
            w=self.w.to(device=dev, dtype=dt),
            u_idx=self.u_idx.to(device=dev),
            v_idx=self.v_idx.to(device=dev),
            edge_dir=self.edge_dir.to(device=dev, dtype=dt),
            cell_coords=self.cell_coords.to(device=dev, dtype=dt),
            grid_shape=self.grid_shape,
            periodic_x=self.periodic_x,
            periodic_y=self.periodic_y,
            geometry_name=self.geometry_name,
            max_vertex_degree=self.max_vertex_degree,
            edge_hodge=None if self.edge_hodge is None else self.edge_hodge.to(device=dev, dtype=dt),
            fast_sphere_ops=self.fast_sphere_ops,
        )
        self._view_cache[key] = view
        return view

    @property
    def active_mask(self) -> torch.Tensor:
        return self.w > 0

    def inv_w_active(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Cached W^{-1} on active cells (0 on dry cells), matching target device & dtype (no artificial area floor)."""
        c = self._inv_w_active
        if c is None or c.device != device or c.dtype != dtype:
            w = self.w.to(device=device, dtype=dtype)
            active = w > 0
            safe_w = torch.where(active, w, torch.ones_like(w))
            c = torch.where(active, 1.0 / safe_w, torch.zeros_like(w))
            self._inv_w_active = c
        return c

    def edge_weight_features(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cached orientation-invariant edge weight features: (log(wu+wv), |log(wv/wu)|, w_harm*sqrt(N_act))."""
        c = self._edge_geom_cache
        if c is None or c[0].device != device or c[0].dtype != dtype:
            w = self.w.to(device=device, dtype=dtype).clamp_min(1e-30)
            wu = w[self.u_idx]
            wv = w[self.v_idx]
            w_sum = torch.log(wu + wv)
            w_rat = (torch.log(wv) - torch.log(wu)).abs()
            n_act = max(1.0, float((self.w > 0).sum().item()))
            w_harm = (2.0 * wu * wv) / (wu + wv).clamp_min(1e-30)
            scale_e = (w_harm * math.sqrt(n_act)).clamp_min(1e-12)
            c = (w_sum, w_rat, scale_e)
            self._edge_geom_cache = c
        return c

    def grad_D(self, psi: torch.Tensor) -> torch.Tensor:
        """Oriented coboundary (D psi)_e = psi[..., v(e)] - psi[..., u(e)]."""
        if self.n_e == 0:
            return psi.new_zeros(psi.shape[:-1] + (0,))
        if self.fast_sphere_ops and self.grid_shape is not None:
            H, W = self.grid_shape
            lead = psi.shape[:-1]
            p2d = psi.reshape(*lead, H, W)
            dx = torch.roll(p2d, shifts=-1, dims=-1) - p2d
            dy = p2d[..., 1:, :] - p2d[..., :-1, :]
            return torch.cat([dx.reshape(*lead, H * W), dy.reshape(*lead, (H - 1) * W)], dim=-1)
        return psi[..., self.v_idx] - psi[..., self.u_idx]

    def _incidence_gather_tables(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministic fixed-valence incidence table (inc_eids [N_v, D], inc_sign [N_v, D]) for zero-atomic div_DT."""
        c = self._inc_gather_cache
        if c is None or c[0].device != device or c[1].dtype != dtype:
            u_np = self.u_idx.detach().cpu().numpy()
            v_np = self.v_idx.detach().cpu().numpy()
            deg = np.zeros(self.n_v, dtype=np.int32)
            np.add.at(deg, u_np, 1)
            np.add.at(deg, v_np, 1)
            dmax = max(1, int(deg.max()))
            eids = np.zeros((self.n_v, dmax), dtype=np.int64)
            signs = np.zeros((self.n_v, dmax), dtype=np.float64)
            pos = np.zeros(self.n_v, dtype=np.int32)
            for eid in range(self.n_e):
                u = int(u_np[eid])
                v = int(v_np[eid])
                eids[v, pos[v]] = eid
                signs[v, pos[v]] = 1.0
                pos[v] += 1
                eids[u, pos[u]] = eid
                signs[u, pos[u]] = -1.0
                pos[u] += 1
            t_eids = torch.from_numpy(eids).to(device=device, dtype=torch.long)
            t_signs = torch.from_numpy(signs).to(device=device, dtype=dtype)
            c = (t_eids, t_signs)
            self._inc_gather_cache = c
        return c

    def div_DT(self, j: torch.Tensor) -> torch.Tensor:
        """Extensive inflow-minus-outflow divergence (D^T j)_i = sum_{v=i} j_e - sum_{u=i} j_e."""
        if self.n_e == 0:
            return j.new_zeros(j.shape[:-1] + (self.n_v,))
        if self.fast_sphere_ops and self.grid_shape is not None:
            H, W = self.grid_shape
            lead = j.shape[:-1]
            nx = H * W
            jx = j[..., :nx].reshape(*lead, H, W)
            jy = j[..., nx:].reshape(*lead, H - 1, W)
            # Zonal: edge (i,j)->(i,(j+1)%W) contributes +jx[i,(j-1)%W] - jx[i,j]
            out = torch.roll(jx, shifts=1, dims=-1) - jx
            # Meridional: edge (i,j)->(i+1,j) contributes +jy[i-1,j] (rows 1..H-1) - jy[i,j] (rows 0..H-2)
            out = out + F.pad(jy, (0, 0, 1, 0)) - F.pad(jy, (0, 0, 0, 1))
            return out.reshape(*lead, nx)
        # Bitwise-deterministic zero-atomic gather incidence sum (eliminates CUDA scatter_add_ non-determinism!)
        inc_eids, inc_signs = self._incidence_gather_tables(j.device, j.dtype)
        lead = j.shape[:-1]
        j_flat = j.reshape(-1, self.n_e)
        out_flat = (j_flat[:, inc_eids] * inc_signs.unsqueeze(0)).sum(dim=-1)
        return out_flat.view(lead + (self.n_v,))

    def div_B(self, j: torch.Tensor) -> torch.Tensor:
        """Intensive weighted divergence B j = W^{-1} D^T j on active cells (0 on dry cells)."""
        raw = self.div_DT(j)
        return raw * self.inv_w_active(j.device, j.dtype)

    def flip_edges(self, sign_vec: torch.Tensor) -> "ConservativeMesh":
        """Reorient edges by S = diag(+-1): swaps (u, v) and negates edge_dir where sign_vec < 0."""
        s = sign_vec.to(device=self.u_idx.device)
        neg = s < 0
        u_new = torch.where(neg, self.v_idx, self.u_idx)
        v_new = torch.where(neg, self.u_idx, self.v_idx)
        dir_new = self.edge_dir * s.to(self.edge_dir.dtype).unsqueeze(-1)
        return ConservativeMesh(
            n_v=self.n_v,
            n_e=self.n_e,
            w=self.w.clone(),
            u_idx=u_new,
            v_idx=v_new,
            edge_dir=dir_new,
            cell_coords=self.cell_coords.clone(),
            grid_shape=self.grid_shape,
            periodic_x=self.periodic_x,
            periodic_y=self.periodic_y,
            geometry_name=self.geometry_name,
            max_vertex_degree=self.max_vertex_degree,
            edge_hodge=None if self.edge_hodge is None else self.edge_hodge.clone(),
            fast_sphere_ops=False,
        )


def _compute_max_degree(n_v: int, u_idx: torch.Tensor, v_idx: torch.Tensor) -> int:
    if u_idx.numel() == 0:
        return 1
    deg = torch.zeros(n_v, dtype=torch.long, device=u_idx.device)
    ones = torch.ones_like(u_idx)
    deg.scatter_add_(0, u_idx, ones)
    deg.scatter_add_(0, v_idx, ones)
    return max(1, int(deg.max().item()))


def build_sphere_mesh(
    nlat: int,
    nlon: int,
    grid_type: str = "equiangular",
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> ConservativeMesh:
    """Build exact conservative S^2 mesh matching torch-harmonics quadrature conventions.

    CRITICAL GEOMETRY RULE:
      Gauss-Legendre weights on cos(theta) in [-1, 1] ALREADY incorporate the latitude Jacobian
      sin(theta) d(theta) = -d(cos(theta)). We NEVER multiply by an extra cos(phi) / sin(theta)!
      Normalized weights satisfy sum_{i,j} w_{i,j} == 1.0 identically (representing dA / (4 pi R^2)).
      - Longitude edges wrap periodically (nlat * nlon edges).
      - Latitude edges connect adjacent latitudes only (no cross-pole edge: polar caps closed).
    """
    dev = torch.device("cpu") if device is None else device
    if grid_type == "legendre-gauss":
        # Nodes mu = cos(theta) in [-1, 1], ordered north (+1) to south (-1)
        mu, gl_w = np.polynomial.legendre.leggauss(nlat)
        mu = mu[::-1].copy()
        gl_w = gl_w[::-1].copy()
        lat_w = gl_w / 2.0  # sum(lat_w) == 1.0 exactly
        theta = np.arccos(np.clip(mu, -1.0, 1.0))  # colatitude in (0, pi)
        lat_rad = 0.5 * math.pi - theta
    elif grid_type == "equiangular":
        # Match torch_harmonics.quadrature.clenshaw_curtis_weights / exact equiangular FV band areas
        # Colatitude cell centers theta_i = (i + 0.5) * pi / nlat, band boundaries [i*pi/nlat, (i+1)*pi/nlat]
        # Exact spherical zone area fraction: (cos(theta_{i-1/2}) - cos(theta_{i+1/2})) / 2
        edges = np.linspace(0.0, math.pi, nlat + 1)
        lat_w = 0.5 * (np.cos(edges[:-1]) - np.cos(edges[1:]))  # exact sum == 1.0, > 0 strictly
        theta = 0.5 * (edges[:-1] + edges[1:])
        lat_rad = 0.5 * math.pi - theta
    else:
        raise ValueError(f"Unknown sphere grid_type: {grid_type}")

    # Cell weights w_{i,j} = lat_w[i] / nlon  ==> sum(w) == 1.0 exactly
    w_2d = np.repeat((lat_w / float(nlon))[:, None], nlon, axis=1)
    lon_rad = np.linspace(0.0, 2.0 * math.pi, nlon, endpoint=False)
    lat_grid, lon_grid = np.meshgrid(lat_rad, lon_rad, indexing="ij")
    cell_coords = torch.tensor(
        np.stack([lat_grid.reshape(-1), lon_grid.reshape(-1)], axis=-1),
        dtype=dtype, device=dev,
    )
    w = torch.tensor(w_2d.reshape(-1), dtype=dtype, device=dev)

    # Structured active edges:
    # 1) Zonal (eastward) periodic edges: (i, j) -> (i, (j+1) % nlon)
    ii_x = np.repeat(np.arange(nlat), nlon)
    jj_x = np.tile(np.arange(nlon), nlat)
    u_x = ii_x * nlon + jj_x
    v_x = ii_x * nlon + ((jj_x + 1) % nlon)
    dir_x = np.tile(np.array([[1.0, 0.0]], dtype=np.float64), (len(u_x), 1))

    # 2) Meridional (southward in grid index) non-periodic edges: (i, j) -> (i+1, j)
    ii_y = np.repeat(np.arange(nlat - 1), nlon)
    jj_y = np.tile(np.arange(nlon), nlat - 1)
    u_y = ii_y * nlon + jj_y
    v_y = (ii_y + 1) * nlon + jj_y
    dir_y = np.tile(np.array([[0.0, 1.0]], dtype=np.float64), (len(u_y), 1))

    u_idx = torch.tensor(np.concatenate([u_x, u_y]), dtype=torch.long, device=dev)
    v_idx = torch.tensor(np.concatenate([v_x, v_y]), dtype=torch.long, device=dev)
    edge_dir = torch.tensor(np.concatenate([dir_x, dir_y], axis=0), dtype=dtype, device=dev)
    max_deg = _compute_max_degree(nlat * nlon, u_idx, v_idx)

    # Exact discrete Riemannian face Hodge star *_1 (Laplace-Beltrami conductance on normalized unit S^2):
    # w_i = dA_i / (4*pi)  ==>  c_e = (face_length / center_distance) / (4*pi)
    dlon = 2.0 * math.pi / float(nlon)
    sin_th = np.clip(np.sin(theta), 1e-8, 1.0)
    # lat_w[i] = sum_j w_{i,j} = 2*pi * sin(theta_i) * dtheta_i / (4*pi) = 0.5 * sin(theta_i) * dtheta_i
    dtheta_band = (2.0 * lat_w) / sin_th
    cx = (dtheta_band / (sin_th * dlon)) / (4.0 * math.pi)  # [nlat]
    cx_edge = np.repeat(cx[:, None], nlon, axis=1).reshape(-1)
    theta_mid = 0.5 * (theta[:-1] + theta[1:])
    dth_mid = np.clip(theta[1:] - theta[:-1], 1e-8, None)
    cy = (np.sin(theta_mid) * dlon / dth_mid) / (4.0 * math.pi)  # [nlat - 1]
    cy_edge = np.repeat(cy[:, None], nlon, axis=1).reshape(-1)
    edge_hodge = torch.tensor(np.concatenate([cx_edge, cy_edge], axis=0), dtype=dtype, device=dev)

    return ConservativeMesh(
        n_v=nlat * nlon,
        n_e=int(u_idx.numel()),
        w=w,
        u_idx=u_idx,
        v_idx=v_idx,
        edge_dir=edge_dir,
        cell_coords=cell_coords,
        grid_shape=(nlat, nlon),
        periodic_x=True,
        periodic_y=False,
        geometry_name=f"sphere_{grid_type}",
        max_vertex_degree=max_deg,
        edge_hodge=edge_hodge,
        fast_sphere_ops=True,
    )


def build_rect_mesh(
    H: int,
    W: int,
    w_2d: Optional[torch.Tensor] = None,
    periodic_x: bool = False,
    periodic_y: bool = False,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> ConservativeMesh:
    """Build exact 2D weighted rectangular mesh (supporting arbitrary land/hole masks w_2d == 0)."""
    dev = torch.device("cpu") if device is None else device
    if w_2d is None:
        w = torch.full((H * W,), 1.0 / float(H * W), dtype=dtype, device=dev)
        active = np.ones((H, W), dtype=bool)
    else:
        w = w_2d.reshape(-1).to(device=dev, dtype=dtype).clamp_min(0.0)
        active = (w_2d.detach().cpu().numpy() > 0)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, H, endpoint=not periodic_y),
        np.linspace(0.0, 1.0, W, endpoint=not periodic_x),
        indexing="ij",
    )
    cell_coords = torch.tensor(
        np.stack([yy.reshape(-1), xx.reshape(-1)], axis=-1), dtype=dtype, device=dev
    )

    u_list: List[int] = []
    v_list: List[int] = []
    d_list: List[Tuple[float, float]] = []

    # Horizontal edges
    nx_e = W if (periodic_x and W > 1) else max(0, W - 1)
    for i in range(H):
        for j in range(nx_e):
            jn = (j + 1) % W
            if active[i, j] and active[i, jn]:
                u_list.append(i * W + j)
                v_list.append(i * W + jn)
                d_list.append((1.0, 0.0))

    # Vertical edges
    ny_e = H if (periodic_y and H > 1) else max(0, H - 1)
    for i in range(ny_e):
        inext = (i + 1) % H
        for j in range(W):
            if active[i, j] and active[inext, j]:
                u_list.append(i * W + j)
                v_list.append(inext * W + j)
                d_list.append((0.0, 1.0))

    u_idx = torch.tensor(u_list, dtype=torch.long, device=dev)
    v_idx = torch.tensor(v_list, dtype=torch.long, device=dev)
    edge_dir = (
        torch.tensor(d_list, dtype=dtype, device=dev)
        if d_list
        else torch.zeros((0, 2), dtype=dtype, device=dev)
    )
    max_deg = _compute_max_degree(H * W, u_idx, v_idx)

    return ConservativeMesh(
        n_v=H * W,
        n_e=len(u_list),
        w=w,
        u_idx=u_idx,
        v_idx=v_idx,
        edge_dir=edge_dir,
        cell_coords=cell_coords,
        grid_shape=(H, W),
        periodic_x=periodic_x,
        periodic_y=periodic_y,
        geometry_name="rect_2d",
        max_vertex_degree=max_deg,
    )


def build_ring_mesh(
    n_cells: int,
    w_vec: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.float64,
    device: Optional[torch.device] = None,
) -> ConservativeMesh:
    """Build 1D heterogeneous periodic ring mesh (matches Codex's 12-cell algebraic check!)."""
    dev = torch.device("cpu") if device is None else device
    w = (
        torch.full((n_cells,), 1.0 / float(n_cells), dtype=dtype, device=dev)
        if w_vec is None
        else w_vec.to(device=dev, dtype=dtype).clamp_min(0.0)
    )
    u_idx = torch.arange(n_cells, dtype=torch.long, device=dev)
    v_idx = (u_idx + 1) % n_cells
    edge_dir = torch.zeros((n_cells, 2), dtype=dtype, device=dev)
    edge_dir[:, 0] = 1.0
    coords = torch.zeros((n_cells, 2), dtype=dtype, device=dev)
    coords[:, 0] = torch.linspace(0.0, 2.0 * math.pi, n_cells + 1, dtype=dtype, device=dev)[:-1]
    return ConservativeMesh(
        n_v=n_cells,
        n_e=n_cells,
        w=w,
        u_idx=u_idx,
        v_idx=v_idx,
        edge_dir=edge_dir,
        cell_coords=coords,
        grid_shape=(1, n_cells),
        periodic_x=True,
        periodic_y=False,
        geometry_name="ring_1d",
        max_vertex_degree=2,
    )


# ==============================================================================
# 2. COLOR-BATCHED OVERLAPPING PATCH PARTITION (ZERO PYTHON LOOP OVER PATCHES!)
# ==============================================================================

@dataclass
class ColorPatchBatch:
    """One color of mutually edge-disjoint & vertex-disjoint patches for batched GPU solve.

    All patches in a color have padded shapes (P, nv_max) and (P, ne_max):
      - v_ids: [P, nv_max] global vertex indices (padded with 0; masked by v_mask)
      - v_mask: [P, nv_max] bool mask of valid active vertices in patch
      - e_ids: [P, ne_max] global edge indices (padded with 0; masked by e_mask)
      - e_mask: [P, ne_max] bool mask of valid active edges in patch
      - local_u, local_v: [P, ne_max] local vertex indices in [0, nv_max - 1]
      - B_local_sign: [P, nv_max, ne_max] dense local incidence (+1 at v, -1 at u, 0 elsewhere)
    """
    v_ids: torch.Tensor
    v_mask: torch.Tensor
    e_ids: torch.Tensor
    e_mask: torch.Tensor
    local_u: torch.Tensor
    local_v: torch.Tensor
    B_local_inc: torch.Tensor
    # Precomputed non-atomic disjoint scatter indices (strictly unique global IDs per color!)
    v_ids_flat: Optional[torch.Tensor] = None
    v_src_flat: Optional[torch.Tensor] = None
    e_ids_flat: Optional[torch.Tensor] = None
    e_src_flat: Optional[torch.Tensor] = None
    all_v_valid: bool = False
    all_e_valid: bool = False

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> "ColorPatchBatch":
        return ColorPatchBatch(
            v_ids=self.v_ids.to(device),
            v_mask=self.v_mask.to(device),
            e_ids=self.e_ids.to(device),
            e_mask=self.e_mask.to(device),
            local_u=self.local_u.to(device),
            local_v=self.local_v.to(device),
            B_local_inc=self.B_local_inc.to(device=device, dtype=self.B_local_inc.dtype if dtype is None else dtype),
            v_ids_flat=None if self.v_ids_flat is None else self.v_ids_flat.to(device),
            v_src_flat=None if self.v_src_flat is None else self.v_src_flat.to(device),
            e_ids_flat=None if self.e_ids_flat is None else self.e_ids_flat.to(device),
            e_src_flat=None if self.e_src_flat is None else self.e_src_flat.to(device),
            all_v_valid=self.all_v_valid,
            all_e_valid=self.all_e_valid,
        )


@dataclass
class PatchPartition:
    """Overlapping local wet-cell patch partition with exact maximum coordinate overlap c_patch."""
    colors: List[ColorPatchBatch]
    c_patch: int
    patch_h: int
    patch_w: int
    stride_h: int
    stride_w: int
    n_patches: int
    covered_edges: int

    def to(self, device: torch.device, dtype: Optional[torch.dtype] = None) -> "PatchPartition":
        return PatchPartition(
            colors=[cb.to(device, dtype) for cb in self.colors],
            c_patch=self.c_patch,
            patch_h=self.patch_h,
            patch_w=self.patch_w,
            stride_h=self.stride_h,
            stride_w=self.stride_w,
            n_patches=self.n_patches,
            covered_edges=self.covered_edges,
        )


def build_structured_patch_partition(
    mesh: ConservativeMesh,
    patch_h: int = 4,
    patch_w: int = 4,
    stride_h: Optional[int] = None,
    stride_w: Optional[int] = None,
    dtype: torch.dtype = torch.float64,
) -> PatchPartition:
    """Build color-batched overlapping local patches on any structured 1D/2D/sphere/masked mesh.

    - Guarantees every patch contains ONLY active wet cells and ONLY active interior edges whose
      BOTH endpoints lie strictly inside that patch (so patches never bridge land/barriers!).
    - Computes the EXACT global max coordinate overlap c_patch = max(max_i c_v(i), max_e c_e(e))
      so 0 <=_G (1 / c_patch) sum_a P_a <=_G I holds unconditionally as an exact theorem!
    - Groups mutually disjoint patches into shift-colors (at most ceil(patch_h/stride_h)*ceil(patch_w/stride_w)
      colors, e.g. ONLY 4 colors for 4x4 patches with stride 2!).
    """
    assert mesh.grid_shape is not None, "Structured patch builder requires mesh.grid_shape=(H, W)"
    H, W = mesh.grid_shape
    ph = min(patch_h, H)
    pw = min(patch_w, W)
    sh = max(1, ph // 2) if stride_h is None else stride_h
    sw = max(1, pw // 2) if stride_w is None else stride_w

    active_v = (mesh.w.detach().cpu().numpy() > 0)
    u_np = mesh.u_idx.detach().cpu().numpy()
    v_np = mesh.v_idx.detach().cpu().numpy()

    # Map unordered vertex pair -> list of edge ids (preserving exact orientation in mesh!)
    pair_to_edges: Dict[Tuple[int, int], List[int]] = {}
    for e_id in range(mesh.n_e):
        a, b = int(u_np[e_id]), int(v_np[e_id])
        key = (a, b) if a < b else (b, a)
        pair_to_edges.setdefault(key, []).append(e_id)

    # Enumerate patch origins (r0, c0) grouped by disjoint color (kr, kc)
    n_col_r = int(math.ceil(ph / float(sh)))
    n_col_c = int(math.ceil(pw / float(sw)))

    # Origin lists
    if mesh.periodic_y and H > ph:
        r_starts = list(range(0, H, sh))
    else:
        r_starts = list(range(0, max(1, H - ph + 1), sh))
        if r_starts[-1] + ph < H:
            r_starts.append(H - ph)

    if mesh.periodic_x and W > pw:
        c_starts = list(range(0, W, sw))
    else:
        c_starts = list(range(0, max(1, W - pw + 1), sw))
        if c_starts[-1] + pw < W:
            c_starts.append(W - pw)

    # Collect all valid active patches first, then assign strictly vertex-disjoint colors!
    valid_patches: List[Tuple[List[int], List[int], Tuple[int, int]]] = []
    v_overlap = np.zeros(mesh.n_v, dtype=np.int64)
    e_overlap = np.zeros(mesh.n_e, dtype=np.int64)

    for ir, r0 in enumerate(r_starts):
        for ic, c0 in enumerate(c_starts):
            # Collect active cells in this patch
            v_list: List[int] = []
            v_set = set()
            for dr in range(ph):
                r = (r0 + dr) % H if mesh.periodic_y else (r0 + dr)
                if r >= H:
                    continue
                for dc in range(pw):
                    c = (c0 + dc) % W if mesh.periodic_x else (c0 + dc)
                    if c >= W:
                        continue
                    vid = r * W + c
                    if active_v[vid] and vid not in v_set:
                        v_set.add(vid)
                        v_list.append(vid)
            if len(v_list) < 2:
                continue

            # Collect all mesh edges with BOTH endpoints strictly inside v_set
            e_list: List[int] = []
            e_seen = set()
            for vid in v_list:
                r, c = divmod(vid, W)
                neighs = []
                if c + 1 < W:
                    neighs.append(r * W + (c + 1))
                elif mesh.periodic_x and W > 1:
                    neighs.append(r * W + 0)
                if r + 1 < H:
                    neighs.append((r + 1) * W + c)
                elif mesh.periodic_y and H > 1:
                    neighs.append(0 * W + c)
                for nid in neighs:
                    if nid in v_set:
                        key = (vid, nid) if vid < nid else (nid, vid)
                        for eid in pair_to_edges.get(key, ()):
                            if eid not in e_seen:
                                e_seen.add(eid)
                                e_list.append(eid)

            if len(e_list) == 0:
                continue

            # Split patch into strictly connected WET components so a patch spanning a narrow
            # land wall/peninsula NEVER shares basis coefficients across disconnected basins!
            local_adj: Dict[int, List[Tuple[int, int]]] = {vid: [] for vid in v_list}
            for eid in e_list:
                eu, ev = int(u_np[eid]), int(v_np[eid])
                local_adj[eu].append((ev, eid))
                local_adj[ev].append((eu, eid))

            pref_col = (ir % n_col_r, ic % n_col_c)
            visited_local = set()
            for start_v in v_list:
                if start_v in visited_local or not local_adj[start_v]:
                    continue
                comp_v: List[int] = []
                comp_e_set = set()
                stack = [start_v]
                visited_local.add(start_v)
                while stack:
                    cur = stack.pop()
                    comp_v.append(cur)
                    for nb, eid in local_adj[cur]:
                        comp_e_set.add(eid)
                        if nb not in visited_local:
                            visited_local.add(nb)
                            stack.append(nb)
                if not comp_e_set:
                    continue
                comp_e = sorted(comp_e_set)
                for vid in comp_v:
                    v_overlap[vid] += 1
                for eid in comp_e:
                    e_overlap[eid] += 1
                valid_patches.append((comp_v, comp_e, pref_col))

    # Strict conflict-free coloring: guarantee NO two patches in the same color share ANY vertex!
    # Preserves canonical 4-color tiling on regular grids while safely handling boundaries/periodic seams.
    color_used_verts: List[set] = []
    color_bins: List[List[Tuple[List[int], List[int]]]] = []
    pref_to_cid: Dict[Tuple[int, int], int] = {}
    for vl, el, pref in valid_patches:
        vset = set(vl)
        placed = False
        if pref in pref_to_cid:
            cid = pref_to_cid[pref]
            if color_used_verts[cid].isdisjoint(vset):
                color_used_verts[cid].update(vset)
                color_bins[cid].append((vl, el))
                placed = True
        else:
            cid = len(color_bins)
            pref_to_cid[pref] = cid
            color_used_verts.append(set(vset))
            color_bins.append([(vl, el)])
            placed = True
        if not placed:
            for cid in range(len(color_bins)):
                if color_used_verts[cid].isdisjoint(vset):
                    color_used_verts[cid].update(vset)
                    color_bins[cid].append((vl, el))
                    placed = True
                    break
        if not placed:
            color_used_verts.append(set(vset))
            color_bins.append([(vl, el)])

    # Pack each strictly vertex-disjoint color into contiguous padded tensors
    color_batches: List[ColorPatchBatch] = []
    total_patches = 0
    dev = mesh.w.device
    for plist in color_bins:
        P = len(plist)
        if P == 0:
            continue
        total_patches += P
        nv_max = max(len(vl) for vl, _ in plist)
        ne_max = max(len(el) for _, el in plist)

        v_ids = torch.zeros((P, nv_max), dtype=torch.long, device=dev)
        v_mask = torch.zeros((P, nv_max), dtype=torch.bool, device=dev)
        e_ids = torch.zeros((P, ne_max), dtype=torch.long, device=dev)
        e_mask = torch.zeros((P, ne_max), dtype=torch.bool, device=dev)
        local_u = torch.zeros((P, ne_max), dtype=torch.long, device=dev)
        local_v = torch.zeros((P, ne_max), dtype=torch.long, device=dev)
        B_inc = torch.zeros((P, nv_max, ne_max), dtype=dtype, device=dev)

        for p_idx, (vl, el) in enumerate(plist):
            g2l = {g: l for l, g in enumerate(vl)}
            v_ids[p_idx, : len(vl)] = torch.tensor(vl, dtype=torch.long, device=dev)
            v_mask[p_idx, : len(vl)] = True
            e_ids[p_idx, : len(el)] = torch.tensor(el, dtype=torch.long, device=dev)
            e_mask[p_idx, : len(el)] = True
            for le, eid in enumerate(el):
                lu = g2l[int(u_np[eid])]
                lv = g2l[int(v_np[eid])]
                local_u[p_idx, le] = lu
                local_v[p_idx, le] = lv
                B_inc[p_idx, lv, le] = 1.0
                B_inc[p_idx, lu, le] = -1.0

        vm_flat = v_mask.reshape(-1)
        em_flat = e_mask.reshape(-1)
        all_v_valid = bool(vm_flat.all().item())
        all_e_valid = bool(em_flat.all().item())
        v_src_flat = None if all_v_valid else torch.nonzero(vm_flat, as_tuple=False).squeeze(-1)
        v_ids_flat = v_ids.reshape(-1) if all_v_valid else v_ids.reshape(-1)[v_src_flat]
        e_src_flat = None if all_e_valid else torch.nonzero(em_flat, as_tuple=False).squeeze(-1)
        e_ids_flat = e_ids.reshape(-1) if all_e_valid else e_ids.reshape(-1)[e_src_flat]

        color_batches.append(
            ColorPatchBatch(
                v_ids=v_ids,
                v_mask=v_mask,
                e_ids=e_ids,
                e_mask=e_mask,
                local_u=local_u,
                local_v=local_v,
                B_local_inc=B_inc,
                v_ids_flat=v_ids_flat,
                v_src_flat=v_src_flat,
                e_ids_flat=e_ids_flat,
                e_src_flat=e_src_flat,
                all_v_valid=all_v_valid,
                all_e_valid=all_e_valid,
            )
        )

    c_v_max = int(v_overlap.max()) if v_overlap.size else 1
    c_e_max = int(e_overlap.max()) if e_overlap.size else 1
    c_patch = max(1, c_v_max, c_e_max)
    covered_edges = int((e_overlap > 0).sum())

    return PatchPartition(
        colors=color_batches,
        c_patch=c_patch,
        patch_h=ph,
        patch_w=pw,
        stride_h=sh,
        stride_w=sw,
        n_patches=total_patches,
        covered_edges=covered_edges,
    )


# ==============================================================================
# 3. FINITE-DEPTH SUBSPACE FLUX CORRECTION OPERATOR (CORE ALGEBRA + LEARNABLE BASIS)
# ==============================================================================

def build_fixed_geometric_basis(
    mesh: ConservativeMesh,
    partition: PatchPartition,
    rank: int = 6,
    dtype: torch.dtype = torch.float64,
) -> List[torch.Tensor]:
    """Build classical fixed orientation-covariant geometric face-transport patterns F_a per color.

    Every mode is constructed by projecting smooth local polynomial vector fields (constant zonal,
    constant meridional, linear convergence/divergence, shear, saddle/curl) onto the oriented edge
    direction `edge_dir`, so flipping any face orientation automatically flips F_a' = S F_a!
    Returns list of [1, P_color, ne_max, rank] tensors (broadcastable across batch B).
    """
    dev = mesh.w.device
    coords = mesh.cell_coords.to(dtype)
    ed = mesh.edge_dir.to(dtype)  # [n_e, 2], flips sign under u <-> v!
    # Handle periodic coordinate wrapping (exact on S^2 longitude [0, 2*pi) and periodic rect [0, 1))
    period_x = (2.0 * math.pi if mesh.geometry_name.startswith(("sphere", "ring")) else 1.0) if mesh.periodic_x else None
    period_y = (1.0) if mesh.periodic_y else None

    cu = coords[mesh.u_idx]
    cv = coords[mesh.v_idx]
    diff_uv = cv - cu
    if period_y is not None:
        diff_uv[:, 0] = (diff_uv[:, 0] + 0.5 * period_y) % period_y - 0.5 * period_y
    if period_x is not None:
        diff_uv[:, 1] = (diff_uv[:, 1] + 0.5 * period_x) % period_x - 0.5 * period_x
    # Orientation-invariant midpoint on torus/sphere/Euclidean: u + 0.5 * shortest_disp(u -> v)
    e_mid = cu + 0.5 * diff_uv
    if period_y is not None:
        e_mid[:, 0] = e_mid[:, 0] % period_y
    if period_x is not None:
        e_mid[:, 1] = e_mid[:, 1] % period_x

    bases: List[torch.Tensor] = []
    for cb in partition.colors:
        P, ne_max = cb.e_ids.shape
        e_dir_p = ed[cb.e_ids]  # [P, ne_max, 2]
        em_p = e_mid[cb.e_ids]  # [P, ne_max, 2]
        mask_f = cb.e_mask.to(dtype).unsqueeze(-1)
        denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        rel = torch.zeros_like(em_p)
        for ax, per in ((0, period_y), (1, period_x)):
            vals = em_p[..., ax]
            m1 = mask_f.squeeze(-1)
            if per is not None:
                ang = (2.0 * math.pi / per) * vals
                s_bar = (torch.sin(ang) * m1).sum(dim=1, keepdim=True)
                c_bar = (torch.cos(ang) * m1).sum(dim=1, keepdim=True)
                ang0 = torch.atan2(s_bar, c_bar)
                d_ang = torch.atan2(torch.sin(ang - ang0), torch.cos(ang - ang0))
                rel[..., ax] = (per / (2.0 * math.pi)) * d_ang * m1
            else:
                c0 = (vals * m1).sum(dim=1, keepdim=True) / denom.squeeze(-1)
                rel[..., ax] = (vals - c0) * m1
        # Normalize relative scale per patch (orientation-invariant!)
        scale = rel.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
        rel = rel / scale  # [P, ne_max, 2]: (dy, dx)
        ry, rx = rel[..., 0], rel[..., 1]
        ex, ey = e_dir_p[..., 0], e_dir_p[..., 1]  # both odd under edge flip!

        # 8 canonical orientation-covariant physical transport modes (all flip sign under u <-> v!):
        # 0: uniform x-transport, 1: uniform y-transport,
        # 2: radial/isotropic divergence (rx*ex + ry*ey), 3: local curl/vorticity (-ry*ex + rx*ey),
        # 4: stretch/strain (rx*ex - ry*ey), 5: cross-shear (ry*ex + rx*ey),
        # 6: quadratic x-jet ((rx^2 - ry^2)*ex), 7: quadratic y-jet ((ry^2 - rx^2)*ey)
        cand = [
            ex,
            ey,
            rx * ex + ry * ey,
            -ry * ex + rx * ey,
            rx * ex - ry * ey,
            ry * ex + rx * ey,
            (rx.square() - ry.square()) * ex,
            (ry.square() - rx.square()) * ey,
        ]
        # If rank > 8, pad with higher harmonic moments (still strictly orientation-covariant!)
        while len(cand) < rank:
            idx = len(cand) - 8
            p_pow = (idx // 2) + 2
            if idx % 2 == 0:
                cand.append((rx ** p_pow) * ex)
            else:
                cand.append((ry ** p_pow) * ey)

        F_col = torch.stack(cand[:rank], dim=-1) * mask_f  # [P, ne_max, rank]
        bases.append(F_col.unsqueeze(0))  # [1, P, ne_max, rank]
    return bases


def apply_elementary_edge_H(
    z_u: torch.Tensor,
    z_j: torch.Tensor,
    mesh: ConservativeMesh,
    inv_sig_eff: torch.Tensor,
    inv_ds: torch.Tensor,
    eps_rel: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact rank-1 elementary edge-projector average H_elem = (1 / c_elem) sum_e P_e(z).

    Guarantees 0 <=_G H_elem <=_G I with c_elem = mesh.max_vertex_degree, exact face-flip
    covariance, and FULL span of V = {(B J, J)} in O(|E|) work with zero matrix inversion!
    """
    if mesh.n_e == 0:
        return torch.zeros_like(z_u), torch.zeros_like(z_j)
    inv_w = mesh.inv_w_active(z_u.device, z_u.dtype)
    q_inv = inv_sig_eff * inv_w  # 1 / (w_i * Sig_i) on active cells, 0 on dry cells
    if mesh.fast_sphere_ops and mesh.grid_shape is not None:
        H, W = mesh.grid_shape
        lead = z_u.shape[:-1]
        q2d = q_inv.reshape(*lead, H, W)
        mx = torch.roll(q2d, shifts=-1, dims=-1) + q2d
        my = q2d[..., 1:, :] + q2d[..., :-1, :]
        m_uv = torch.cat([mx.reshape(*lead, H * W), my.reshape(*lead, (H - 1) * W)], dim=-1)
    else:
        u_i, v_i = mesh.u_idx, mesh.v_idx
        m_uv = q_inv[..., v_i] + q_inv[..., u_i]

    # Exact rank-1 Gram denominator m_e = T_e^T G T_e = 1/(w_v Sig_v) + 1/(w_u Sig_u) + 1/D_{s,e}
    m_e = (m_uv + inv_ds) * (1.0 + eps_rel) + (1e-30 if z_u.dtype == torch.float64 else 1e-18)
    # Exact numerator n_e = T_e^T G z = (D (Sig^{-1} z_u))_e + D_{s,e}^{-1} z_{j,e}
    n_e = mesh.grad_D(inv_sig_eff * z_u) + inv_ds * z_j
    delta_j = (n_e / m_e) / float(mesh.max_vertex_degree)
    delta_u = mesh.div_B(delta_j)
    return delta_u, delta_j


def subspace_flux_correct(
    x_u: torch.Tensor,
    x_j: torch.Tensor,
    mesh: ConservativeMesh,
    partition: PatchPartition,
    sig_eff: torch.Tensor,
    ds: torch.Tensor,
    patch_bases: List[torch.Tensor],
    k_passes: int = 2,
    alpha: float = 0.85,
    sweep_mode: str = "schwarz",
    anchor_prior: bool = True,
    eps_rel: Optional[float] = None,
    solve_gram_fp64: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Finite-Depth Local Subspace Flux Correction.

    Supports two initializations (both strictly conservative y_k = (B J_k, J_k) in V for EVERY k >= 1):
      - anchor_prior=False (zero-anchored):
            y_k = [I - E^k] x,  guaranteeing unconditional ||y_k||_G <= ||x||_G for every k >= 1.
      - anchor_prior=True (prior-anchored — default for physical dynamics with flux prior j_0 = x_j!):
            Starts at the exact feasible flux prior y_0 = (B x_j, x_j) in V and applies k finite-depth
            subspace passes to the state-flux discrepancy x - y_0 = (x_u - B x_j, 0):
                y_k = y_0 + [I - E^k](x - y_0).
            Guarantees for EVERY deployed finite depth k >= 1:
              1) Exact Local & Arbitrary Cut Budget: y_k = (B J_k, J_k) in V.
              2) Exact Finite-Depth Variational Descent:
                   ||y_k - x||_G <= ||y_{k-1} - x||_G <= ... <= ||y_0 - x||_G,
                   ||y_k - P_V^G x||_G <= ||E|_V||_G^k * ||y_0 - P_V^G x||_G.
              3) Zero Planetary-Wave Attenuation Consistency: if x_u == B x_j (already conservative),
                   y_k === (B x_j, x_j) identically at k = 1 with ZERO high-pass damping!
              4) Exact G-Energy Contraction ||y_k||_G <= ||x||_G when x_j == 0.
              5) Strict Finite-Range Locality of residual reconciliation (perturbing x_u has ZERO
                   effect beyond k patch hops!).

    Supports two provably G-contractive finite-depth sweeps (0 <=_G E <=_G I):
      - sweep_mode="additive": E = I - H, where H = alpha*(1/c_patch) sum_a P_a + (1-alpha)*H_elem.
      - sweep_mode="schwarz":  E = E_half^{*_G} E_half across strictly vertex-disjoint patch colors.
    """
    assert k_passes >= 1, "k_passes must be >= 1"
    assert 0.0 <= alpha <= 1.0, "alpha must lie in [0, 1]"
    assert sweep_mode in ("additive", "schwarz"), f"Unknown sweep_mode: {sweep_mode}"

    dt = x_u.dtype
    dev = x_u.device
    B_sz = x_u.shape[0]
    eps_floor = 1e-30 if dt == torch.float64 else 1e-18
    erel = (1e-12 if dt == torch.float64 else 1e-6) if eps_rel is None else eps_rel

    w = mesh.w.to(device=dev, dtype=dt)
    active = (w > 0).to(dt)
    x_u_act = x_u * active

    inv_sig = active / sig_eff.clamp_min(eps_floor)  # [B, N_v], zero on dry cells
    g_u = w * inv_sig                                # [B, N_v] = W Sigma_eff^{-1}
    inv_ds = 1.0 / ds.clamp_min(eps_floor)           # [B, N_e] = D_s^{-1}

    # Precompute patch operators (T_u, F_eff, G_Tu_T, G_Tj_T, M_inv) ONCE across all k passes!
    precomp = []
    gram_dt = torch.float64 if (solve_gram_fp64 or dt == torch.float64) else torch.float32
    gram_floor = 1e-30 if gram_dt == torch.float64 else 1e-12

    if alpha > 0.0:
        n_colors = len(partition.colors)
        same_shape = (n_colors > 1) and all(
            cb.v_ids.shape[1] == partition.colors[0].v_ids.shape[1]
            and cb.e_ids.shape[1] == partition.colors[0].e_ids.shape[1]
            and patch_bases[c].shape[-1] == patch_bases[0].shape[-1]
            for c, cb in enumerate(partition.colors)
        )
        if same_shape:
            # Stack all colors into ONE single batched GEMM + ONE batched Cholesky + ONE batched cholesky_inverse!
            p_counts = [cb.v_ids.shape[0] for cb in partition.colors]
            v_ids_all = torch.cat([cb.v_ids for cb in partition.colors], dim=0)
            v_mask_all = torch.cat([cb.v_mask for cb in partition.colors], dim=0)
            e_ids_all = torch.cat([cb.e_ids for cb in partition.colors], dim=0)
            e_mask_all = torch.cat([cb.e_mask for cb in partition.colors], dim=0)
            B_inc_all = torch.cat([cb.B_local_inc.to(device=dev, dtype=dt) for cb in partition.colors], dim=0)
            F_list = []
            for cb, F_a in zip(partition.colors, patch_bases):
                F_c = F_a.to(device=dev, dtype=dt)
                if F_c.shape[0] == 1 and B_sz > 1:
                    F_c = F_c.expand(B_sz, -1, -1, -1)
                if not cb.all_e_valid:
                    F_c = F_c * cb.e_mask.to(dtype=dt).view(1, cb.e_ids.shape[0], cb.e_ids.shape[1], 1)
                F_list.append(F_c)
            F_all = torch.cat(F_list, dim=1)  # [B, P_tot, ne_max, r]

            inv_w_act = mesh.inv_w_active(dev, dt)
            inv_w_p = inv_w_act[v_ids_all] * v_mask_all.to(dt)
            B_loc_all = B_inc_all * inv_w_p.unsqueeze(-1)  # [P_tot, nv_max, ne_max]
            T_u_all = torch.matmul(B_loc_all.unsqueeze(0), F_all)  # [B, P_tot, nv_max, r]

            g_u_p = g_u[:, v_ids_all] * v_mask_all.to(dt).unsqueeze(0)
            g_j_p = inv_ds[:, e_ids_all] * e_mask_all.to(dt).unsqueeze(0)
            G_Tu_all = T_u_all * g_u_p.unsqueeze(-1)
            G_Tj_all = F_all * g_j_p.unsqueeze(-1)

            M_all = (
                torch.matmul(T_u_all.to(gram_dt).transpose(-1, -2), G_Tu_all.to(gram_dt))
                + torch.matmul(F_all.to(gram_dt).transpose(-1, -2), G_Tj_all.to(gram_dt))
            )
            r_dim = M_all.shape[-1]
            diag_m = M_all.diagonal(dim1=-2, dim2=-1)
            m_scale = diag_m.mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(gram_floor)
            eye_r = torch.eye(r_dim, device=dev, dtype=gram_dt).view(1, 1, r_dim, r_dim)
            M_reg = M_all + (erel * m_scale + gram_floor) * eye_r
            L_all = torch.linalg.cholesky(M_reg)
            M_inv_all = torch.cholesky_inverse(L_all).to(dt)

            G_Tu_T_all = G_Tu_all.transpose(-1, -2).contiguous()
            G_Tj_T_all = G_Tj_all.transpose(-1, -2).contiguous()

            off = 0
            for cb, pc in zip(partition.colors, p_counts):
                sl = slice(off, off + pc)
                precomp.append((cb, T_u_all[:, sl], F_all[:, sl], G_Tu_T_all[:, sl], G_Tj_T_all[:, sl], M_inv_all[:, sl]))
                off += pc
        else:
            inv_w_act = mesh.inv_w_active(dev, dt)
            for cb, F_a in zip(partition.colors, patch_bases):
                F_eff = F_a.to(device=dev, dtype=dt)
                if F_eff.shape[0] == 1 and B_sz > 1:
                    F_eff = F_eff.expand(B_sz, -1, -1, -1)
                if not cb.all_e_valid:
                    e_mask_f = cb.e_mask.to(dtype=dt).view(1, cb.e_ids.shape[0], cb.e_ids.shape[1], 1)
                    F_eff = F_eff * e_mask_f  # [B, P, ne_max, r]

                v_mask_f = cb.v_mask.to(dt)
                inv_w_p = inv_w_act[cb.v_ids] * v_mask_f
                B_loc = cb.B_local_inc.to(device=dev, dtype=dt) * inv_w_p.unsqueeze(-1)
                T_u = torch.matmul(B_loc.unsqueeze(0), F_eff)

                g_u_p = g_u[:, cb.v_ids] * v_mask_f.unsqueeze(0)
                g_j_p = inv_ds[:, cb.e_ids] * cb.e_mask.to(dt).unsqueeze(0)

                G_Tu = T_u * g_u_p.unsqueeze(-1)
                G_Tj = F_eff * g_j_p.unsqueeze(-1)

                M_a = (
                    torch.matmul(T_u.to(gram_dt).transpose(-1, -2), G_Tu.to(gram_dt))
                    + torch.matmul(F_eff.to(gram_dt).transpose(-1, -2), G_Tj.to(gram_dt))
                )
                r_dim = M_a.shape[-1]
                diag_m = M_a.diagonal(dim1=-2, dim2=-1)
                m_scale = diag_m.mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(gram_floor)
                eye_r = torch.eye(r_dim, device=dev, dtype=gram_dt).view(1, 1, r_dim, r_dim)
                M_reg = M_a + (erel * m_scale + gram_floor) * eye_r
                L_a = torch.linalg.cholesky(M_reg)
                M_inv = torch.cholesky_inverse(L_a).to(dt)
                precomp.append((cb, T_u, F_eff, G_Tu.transpose(-1, -2).contiguous(), G_Tj.transpose(-1, -2).contiguous(), M_inv))

    def _apply_color_schwarz(entry, zu: torch.Tensor, zj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cb, T_u, F_eff, G_Tu_T, G_Tj_T, M_inv = entry
        zu_p = zu[:, cb.v_ids]
        zj_p = zj[:, cb.e_ids]
        rhs = torch.matmul(G_Tu_T, zu_p.unsqueeze(-1)) + torch.matmul(G_Tj_T, zj_p.unsqueeze(-1))
        coeff = torch.matmul(M_inv, rhs)
        dj_p = torch.matmul(F_eff, coeff).squeeze(-1)
        du_p = torch.matmul(T_u, coeff).squeeze(-1)
        zu_new = (zu_p - du_p).reshape(B_sz, -1)
        zj_new = (zj_p - dj_p).reshape(B_sz, -1)
        if cb.all_v_valid:
            zu = zu.index_copy(1, cb.v_ids_flat, zu_new)
        else:
            zu = zu.index_copy(1, cb.v_ids_flat, zu_new[:, cb.v_src_flat])
        if cb.all_e_valid:
            zj = zj.index_copy(1, cb.e_ids_flat, zj_new)
        else:
            zj = zj.index_copy(1, cb.e_ids_flat, zj_new[:, cb.e_src_flat])
        return zu, zj

    def _project_color_j(entry, zu: torch.Tensor, zj: torch.Tensor) -> Tuple[ColorPatchBatch, torch.Tensor]:
        cb, _, F_eff, G_Tu_T, G_Tj_T, M_inv = entry
        zu_p = zu[:, cb.v_ids]
        zj_p = zj[:, cb.e_ids]
        rhs = torch.matmul(G_Tu_T, zu_p.unsqueeze(-1)) + torch.matmul(G_Tj_T, zj_p.unsqueeze(-1))
        coeff = torch.matmul(M_inv, rhs)
        dj_p = torch.matmul(F_eff, coeff).squeeze(-1).reshape(B_sz, -1)
        if not cb.all_e_valid:
            dj_p = dj_p[:, cb.e_src_flat]
        return cb, dj_p

    # Exact invariant across ALL passes (additive & schwarz): yj + zj === x_j!
    # Therefore we ONLY track (zu, zj) inside the loop and recover yj = x_j - zj ONCE at the end!
    if anchor_prior:
        zu = x_u_act - mesh.div_B(x_j)
        zj = torch.zeros_like(x_j)
    else:
        zu = x_u_act
        zj = x_j

    if sweep_mode == "additive":
        def apply_H(zu_in: torch.Tensor, zj_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            hj_tot = torch.zeros_like(zj_in)
            if alpha > 0.0:
                inv_c = alpha / float(partition.c_patch)
                for entry in precomp:
                    cb, dj_valid = _project_color_j(entry, zu_in, zj_in)
                    hj_tot = hj_tot.index_add(1, cb.e_ids_flat, inv_c * dj_valid)
                hu_tot = mesh.div_B(hj_tot)
            else:
                hu_tot = torch.zeros_like(zu_in)
            if alpha < 1.0:
                eu, ej = apply_elementary_edge_H(zu_in, zj_in, mesh, inv_sig, inv_ds, eps_rel=erel)
                w_elem = 1.0 - alpha
                hu_tot = hu_tot + w_elem * eu
                hj_tot = hj_tot + w_elem * ej
            return hu_tot, hj_tot

        for _ in range(k_passes):
            hu, hj = apply_H(zu, zj)
            zu = zu - hu
            zj = zj - hj
    else:
        # Symmetric color-alternating Schwarz: E_sym = E_half^{*_G} E_half (0 <=_G E_sym <=_G I!)
        use_elem = (alpha < 1.0)
        for _ in range(k_passes):
            if alpha > 0.0:
                for entry in precomp:
                    zu, zj = _apply_color_schwarz(entry, zu, zj)
            if use_elem:
                eu, ej = apply_elementary_edge_H(zu, zj, mesh, inv_sig, inv_ds, eps_rel=erel)
                zu = zu - eu
                zj = zj - ej
                eu2, ej2 = apply_elementary_edge_H(zu, zj, mesh, inv_sig, inv_ds, eps_rel=erel)
                zu = zu - eu2
                zj = zj - ej2
            if alpha > 0.0:
                for entry in reversed(precomp):
                    zu, zj = _apply_color_schwarz(entry, zu, zj)

    # Exact recovery via invariant yj + zj === x_j and y_u === B y_j to machine precision!
    yj = x_j - zj
    yu = mesh.div_B(yj)
    return yu, yj


# ==============================================================================
# 4. ORIENTATION-COVARIANT LEARNED PATCH BASIS GENERATOR MODULE
# ==============================================================================

class OrientationCovariantPatchBasis(nn.Module):
    """Generates strictly orientation-covariant local face-transport basis F_a(h, J_theta).

    Proof of exact face-reorientation covariance (S = diag(+-1)):
      - Invariant edge inputs phi_inv(e) depend ONLY on symmetric pair stats:
        [0.5*(h_u + h_v), |h_v - h_u|, |J_theta_e|, log(w_u + w_v), |log(w_v) - log(w_u)|].
      - Odd-parity covariant edge signals phi_cov(e) are:
        [edge_dir_x, edge_dir_y, D(q(h))_e, J_theta_e],
        EVERY channel of which flips sign identically when u(e) <-> v(e) and J_e -> -J_e.
      - Patch-level MLP mixes phi_inv across edges in patch a (invariant!) to produce weights
        A_{a, e, m, r}, then contracts F_{a, e, r} = sum_m A_{a, e, m, r} * phi_cov_{a, e, m}.
      - Therefore F_a' = S F_a holds to machine precision (~1e-15), guaranteeing B' J_k' === B J_k!
    """

    def __init__(
        self,
        feat_dim: int,
        rank: int = 6,
        n_cov_channels: int = 4,
        hidden_dim: int = 48,
        basis_mode: str = "learned",
        include_geo_skip: bool = True,
    ):
        super().__init__()
        assert basis_mode in ("learned", "fixed")
        self.feat_dim = int(feat_dim)
        self.rank = int(rank)
        self.n_cov_channels = int(n_cov_channels)
        self.basis_mode = basis_mode
        self.include_geo_skip = bool(include_geo_skip)

        if basis_mode == "learned":
            # Scalar potentials q(h) whose coboundary D q(h) gives odd-parity covariant edge signals
            self.cov_pot = nn.Linear(feat_dim, n_cov_channels)
            # Total odd-parity channels per edge: 2 (edge_dir) + n_cov_channels + 1 (J_theta)
            self.total_cov = 2 + n_cov_channels + 1
            in_inv = 2 * feat_dim + 3  # mean(h), |diff(h)|, |J_theta|, log(w_u+w_v), |log(w_v/w_u)|
            self.edge_enc = nn.Sequential(
                nn.Linear(in_inv, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
            )
            # Patch-context conditioning (mean-pooled invariant patch features -> edge-specific weights)
            self.weight_head = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.total_cov * rank),
            )
            # Small initialization near zero so initial learned basis smoothly perturbs geometric skip
            nn.init.normal_(self.weight_head[-1].weight, std=0.05)
            nn.init.zeros_(self.weight_head[-1].bias)
            if include_geo_skip:
                self.geo_gate = nn.Parameter(torch.ones(rank))
        else:
            self.cov_pot = None
            self.edge_enc = None
            self.weight_head = None

    def forward(
        self,
        h_node: torch.Tensor,
        j_prior: torch.Tensor,
        mesh: ConservativeMesh,
        partition: PatchPartition,
        fixed_bases: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        """Compute orientation-covariant patch bases [B, P_col, ne_max, rank] for every color."""
        if self.basis_mode == "fixed":
            return fixed_bases

        B_sz = h_node.shape[0]
        dt = h_node.dtype
        dev = h_node.device
        u_i, v_i = mesh.u_idx, mesh.v_idx

        # 1) Strictly orientation-invariant edge features: [B, N_e, 2*d + 3]
        hu = h_node[:, u_i, :]
        hv = h_node[:, v_i, :]
        h_mean = 0.5 * (hu + hv)
        h_adiff = (hv - hu).abs()
        j_abs = j_prior.abs().unsqueeze(-1)
        w = mesh.w.to(device=dev, dtype=dt).clamp_min(1e-30)
        wu = w[u_i]
        wv = w[v_i]
        w_sum = torch.log(wu + wv).view(1, -1, 1).expand(B_sz, -1, 1)
        w_rat = (torch.log(wv) - torch.log(wu)).abs().view(1, -1, 1).expand(B_sz, -1, 1)
        phi_inv = torch.cat([h_mean, h_adiff, j_abs, w_sum, w_rat], dim=-1)  # [B, N_e, in_inv]
        e_feat = self.edge_enc(phi_inv)  # [B, N_e, hidden_dim]

        # 2) Strictly odd-parity orientation-covariant edge signals: [B, N_e, total_cov]
        q_node = self.cov_pot(h_node)  # [B, N_v, n_cov_channels]
        dq_edge = q_node[:, v_i, :] - q_node[:, u_i, :]  # flips sign under u <-> v!
        ed_exp = mesh.edge_dir.to(device=dev, dtype=dt).unsqueeze(0).expand(B_sz, -1, -1)
        phi_cov = torch.cat([ed_exp, dq_edge, j_prior.unsqueeze(-1)], dim=-1)  # [B, N_e, total_cov]

        # 3) Per-color patch-context invariant weights contracted with odd-parity signals
        out_bases: List[torch.Tensor] = []
        for cb, F_geo in zip(partition.colors, fixed_bases):
            e_mask_f = cb.e_mask.to(dtype=dt).view(1, cb.e_ids.shape[0], cb.e_ids.shape[1], 1)
            ef_p = e_feat[:, cb.e_ids, :] * e_mask_f  # [B, P, ne_max, hidden]
            denom = e_mask_f.sum(dim=2, keepdim=True).clamp_min(1.0)
            p_ctx = (ef_p.sum(dim=2, keepdim=True) / denom).expand_as(ef_p)
            w_raw = self.weight_head(torch.cat([ef_p, p_ctx], dim=-1))  # [B, P, ne_max, total_cov * rank]
            w_mat = w_raw.view(B_sz, cb.e_ids.shape[0], cb.e_ids.shape[1], self.total_cov, self.rank)

            cov_p = phi_cov[:, cb.e_ids, :]  # [B, P, ne_max, total_cov]
            F_learn = torch.einsum("bpemr,bpem->bper", w_mat, cov_p) * e_mask_f
            if self.include_geo_skip:
                gate = self.geo_gate.to(device=dev, dtype=dt).view(1, 1, 1, self.rank)
                F_learn = F_learn + gate * F_geo.to(device=dev, dtype=dt)
            out_bases.append(F_learn)
        return out_bases


# ==============================================================================
# 5. GENERALIZED GRAPH / MANIFOLD ZALESAK FCT BOX LIMITER
# ==============================================================================

def zalesak_box_limit_mesh(
    base_state: torch.Tensor,
    j_flux: torch.Tensor,
    mesh: ConservativeMesh,
    u_min: Optional[float] = None,
    u_max: Optional[float] = None,
    eps: float = 1e-30,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact conservative Zalesak Flux-Corrected Transport (FCT) on ANY ConservativeMesh.

    Applies symmetric face limiting factors alpha_e in [0, 1] around a feasible source-adjusted
    base state `base_state = p + S_prescribed`:
        u_lim = base_state + B (alpha * j_flux).
    Guarantees:
      - Exact global & per-component mass conservation (sum_{i in C} w_i u_lim_i == sum_{i in C} w_i base_i)
      - Strict box bounds u_min <= u_lim <= u_max on every active cell where base_state is feasible!
      - Orientation covariance under arbitrary face sign flips S = diag(+-1)!

    Returns: (u_lim, j_lim, alpha_e)
    """
    if (u_min is None and u_max is None) or mesh.n_e == 0:
        return base_state + mesh.div_B(j_flux), j_flux, torch.ones_like(j_flux)

    dt = base_state.dtype
    dev = base_state.device
    w = mesh.w.to(device=dev, dtype=dt)
    active = w > 0
    u_i, v_i = mesh.u_idx, mesh.v_idx
    lead = j_flux.shape[:-1]
    j_flat = j_flux.reshape(-1, mesh.n_e)
    b_flat = base_state.reshape(-1, mesh.n_v)
    B_sz = j_flat.shape[0]

    # Separate positive inflows (P_plus) and positive outflows (P_minus) at every cell:
    # Edge e contributes +j_e to cell v(e) and -j_e to cell u(e).
    pos_j = j_flat.clamp_min(0.0)
    neg_j = (-j_flat).clamp_min(0.0)
    if mesh.fast_sphere_ops and mesh.grid_shape is not None:
        H, W = mesh.grid_shape
        nx = H * W
        pos_jx = pos_j[:, :nx].reshape(B_sz, H, W)
        pos_jy = pos_j[:, nx:].reshape(B_sz, H - 1, W)
        neg_jx = neg_j[:, :nx].reshape(B_sz, H, W)
        neg_jy = neg_j[:, nx:].reshape(B_sz, H - 1, W)
        P_plus = (
            torch.roll(pos_jx, shifts=1, dims=-1)
            + neg_jx
            + F.pad(pos_jy, (0, 0, 1, 0))
            + F.pad(neg_jy, (0, 0, 0, 1))
        ).reshape(B_sz, nx)
        P_minus = (
            pos_jx
            + torch.roll(neg_jx, shifts=1, dims=-1)
            + F.pad(pos_jy, (0, 0, 0, 1))
            + F.pad(neg_jy, (0, 0, 1, 0))
        ).reshape(B_sz, nx)
    else:
        v_exp = v_i.unsqueeze(0).expand(B_sz, -1)
        u_exp = u_i.unsqueeze(0).expand(B_sz, -1)

        P_plus = j_flat.new_zeros((B_sz, mesh.n_v))
        P_minus = j_flat.new_zeros((B_sz, mesh.n_v))
        P_plus.scatter_add_(1, v_exp, pos_j)
        P_plus.scatter_add_(1, u_exp, neg_j)
        P_minus.scatter_add_(1, u_exp, pos_j)
        P_minus.scatter_add_(1, v_exp, neg_j)

    ones = torch.ones((B_sz, mesh.n_v), device=dev, dtype=dt)
    R_plus = ones
    R_minus = ones
    if u_max is not None:
        Q_plus = (w * (float(u_max) - b_flat)).clamp_min(0.0)
        lim_p = P_plus > Q_plus
        safe_Pp = torch.where(lim_p, P_plus, ones)
        R_plus = torch.where(lim_p, (Q_plus / safe_Pp).clamp(0.0, 1.0), ones)
    if u_min is not None:
        Q_minus = (w * (b_flat - float(u_min))).clamp_min(0.0)
        lim_m = P_minus > Q_minus
        safe_Pm = torch.where(lim_m, P_minus, ones)
        R_minus = torch.where(lim_m, (Q_minus / safe_Pm).clamp(0.0, 1.0), ones)

    # Edge-wise symmetric limiter factor:
    # If j_e >= 0 (flows u -> v): bounded by min(R_minus[u], R_plus[v])
    # If j_e <  0 (flows v -> u): bounded by min(R_minus[v], R_plus[u])
    a_pos = torch.minimum(R_minus[:, u_i], R_plus[:, v_i])
    a_neg = torch.minimum(R_minus[:, v_i], R_plus[:, u_i])
    alpha_flat = torch.where(j_flat >= 0.0, a_pos, a_neg)
    j_lim = (alpha_flat * j_flat).view(lead + (mesh.n_e,))
    alpha_e = alpha_flat.view(lead + (mesh.n_e,))
    u_lim = torch.where(active, base_state + mesh.div_B(j_lim), base_state)
    return u_lim, j_lim, alpha_e


# ==============================================================================
# 6. GENERALIZED MESH EXACT CoRe-NO v6.1 SOLVER (FOR FAIR APPLE-TO-APPLE COMPARISON)
# ==============================================================================

def _mesh_matvec(
    psi: torch.Tensor,
    diag_node: torch.Tensor,
    ds: torch.Tensor,
    mesh: ConservativeMesh,
) -> torch.Tensor:
    """Apply SPD operator A psi = diag_node * psi + D^T (ds * D psi) on ANY ConservativeMesh."""
    dpsi = mesh.grad_D(psi)
    return diag_node * psi + mesh.div_DT(ds * dpsi)


class _SPDMeshSolveFn(torch.autograd.Function):
    """Exact implicit-adjoint PCG solver for A psi = rhs on ANY ConservativeMesh (v6.1 comparator)."""

    @staticmethod
    def _pcg(
        diag_node: torch.Tensor,
        ds: torch.Tensor,
        rhs: torch.Tensor,
        mesh: ConservativeMesh,
        tol: float,
        max_iter: int,
    ) -> torch.Tensor:
        # Jacobi diagonal preconditioner: diag(A) = diag_node + sum_{e incident i} ds_e
        B_sz = rhs.shape[0]
        deg_ds = torch.zeros_like(diag_node)
        if mesh.n_e > 0:
            v_exp = mesh.v_idx.unsqueeze(0).expand(B_sz, -1)
            u_exp = mesh.u_idx.unsqueeze(0).expand(B_sz, -1)
            deg_ds.scatter_add_(1, v_exp, ds)
            deg_ds.scatter_add_(1, u_exp, ds)
        inv_diag = 1.0 / (diag_node + deg_ds).clamp_min(1e-30 if rhs.dtype == torch.float64 else 1e-18)

        x = torch.zeros_like(rhs)
        r = rhs.clone()
        z = inv_diag * r
        p = z.clone()
        rz = (r * z).sum(dim=-1, keepdim=True)
        rhs_norm = rhs.norm(dim=-1, keepdim=True).clamp_min(1e-30)

        iters_used = 0
        converged = bool((r.norm(dim=-1, keepdim=True) <= tol * rhs_norm).all().item())
        check_every = 10 if max_iter >= 40 else 1
        for it in range(1, max_iter + 1):
            if converged:
                break
            iters_used = it
            Ap = _mesh_matvec(p, diag_node, ds, mesh)
            pAp = (p * Ap).sum(dim=-1, keepdim=True).clamp_min(1e-30)
            step = rz / pAp
            x = x + step * p
            r = r - step * Ap
            if (it % check_every == 0) or (it == max_iter):
                if bool((r.norm(dim=-1, keepdim=True) <= tol * rhs_norm).all().item()):
                    # Certify TRUE residual ||A x - rhs|| / ||rhs|| (never trust recursive r alone!)
                    r_true = rhs - _mesh_matvec(x, diag_node, ds, mesh)
                    if bool((r_true.norm(dim=-1, keepdim=True) <= tol * rhs_norm).all().item()):
                        converged = True
                        break
                    r = r_true
            z = inv_diag * r
            rz_new = (r * z).sum(dim=-1, keepdim=True)
            beta = rz_new / rz.clamp_min(1e-30)
            p = z + beta * p
            rz = rz_new

        # Record true achieved residual & cap-hit statistics on mesh for transparent reporting!
        with torch.no_grad():
            r_final = rhs - _mesh_matvec(x, diag_node, ds, mesh)
            rel_res = (r_final.norm(dim=-1) / rhs_norm.squeeze(-1))
            setattr(mesh, "_last_pcg_stats", {
                "iters": int(iters_used),
                "max_iter": int(max_iter),
                "tol": float(tol),
                "hit_cap": bool(not converged),
                "true_rel_res_max": float(rel_res.max().item()),
                "true_rel_res_mean": float(rel_res.mean().item()),
                "dtype": str(rhs.dtype),
            })
        return x

    @staticmethod
    def forward(ctx, diag_node, ds, rhs, mesh: ConservativeMesh, tol: float, max_iter: int):
        psi = _SPDMeshSolveFn._pcg(diag_node, ds, rhs, mesh, tol=tol, max_iter=max_iter)
        ctx.save_for_backward(diag_node, ds, psi)
        ctx.mesh = mesh
        ctx.tol = tol
        ctx.max_iter = max_iter
        return psi

    @staticmethod
    def backward(ctx, grad_psi):
        diag_node, ds, psi = ctx.saved_tensors
        mesh = ctx.mesh
        lam = _SPDMeshSolveFn._pcg(diag_node, ds, grad_psi, mesh, tol=ctx.tol, max_iter=ctx.max_iter)
        grad_rhs = lam
        grad_diag = -lam * psi
        grad_ds = -(mesh.grad_D(lam) * mesh.grad_D(psi))
        return grad_diag, grad_ds, grad_rhs, None, None, None


def hdiv_wiener_mesh(
    r: torch.Tensor,
    sigma2: torch.Tensor,
    du: torch.Tensor,
    ds: torch.Tensor,
    mesh: ConservativeMesh,
    j0: Optional[torch.Tensor] = None,
    tol: float = 1e-6,
    max_iter: int = 200,
    solve_fp64: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CoRe-NO v6.1 Dual Flux-Prior Screened H(div)-Wiener solver on ANY ConservativeMesh."""
    dt = torch.float64 if (solve_fp64 or r.dtype == torch.float64) else torch.float32
    eps_fl = 1e-30 if dt == torch.float64 else 1e-18
    rd = r.to(dt)
    sig = sigma2.to(dt).clamp_min(eps_fl)
    du_d = du.to(dt).clamp_min(eps_fl)
    ds_d = ds.to(dt).clamp_min(0.0)
    mesh_use = mesh.to(r.device, dt) if (mesh.w.dtype != dt or mesh.w.device != r.device) else mesh
    w = mesh_use.w
    active = w > 0

    lam_loc = du_d / (du_d + sig)
    sig_eff = (du_d * sig) / (du_d + sig)
    diag_node = torch.where(active, w * sig_eff, torch.ones_like(rd))

    if j0 is not None:
        j0_d = j0.to(dt)
        rhs = w * lam_loc * rd - mesh_use.div_DT(j0_d)
    else:
        j0_d = None
        rhs = w * lam_loc * rd
    rhs = torch.where(active, rhs, torch.zeros_like(rhs))

    tol_use = min(tol, 1e-10 if solve_fp64 and r.dtype != torch.float64 else 1e-13) if dt == torch.float64 else max(tol, 1e-5)
    iter_use = max(max_iter, 1000) if dt == torch.float64 else max(max_iter, 350)
    psi = _SPDMeshSolveFn.apply(diag_node, ds_d, rhs, mesh_use, tol_use, iter_use)
    if mesh_use is not mesh and hasattr(mesh_use, "_last_pcg_stats"):
        setattr(mesh, "_last_pcg_stats", getattr(mesh_use, "_last_pcg_stats"))

    j_out = ds_d * mesh_use.grad_D(psi)
    if j0_d is not None:
        j_out = j_out + j0_d
    delta_u = mesh_use.div_B(j_out)
    return delta_u.to(r.dtype), psi.to(r.dtype), j_out.to(r.dtype)


def probconserv_mesh(
    r: torch.Tensor,
    sigma2: torch.Tensor,
    mesh: ConservativeMesh,
) -> torch.Tensor:
    """Exact component-wise weighted ProbConserv on ANY ConservativeMesh (caches components!)."""
    dt = torch.float64 if r.dtype == torch.float64 else torch.float32
    rd = r.to(dt)
    sig = sigma2.to(dt).clamp_min(1e-12)
    w = mesh.w.to(device=r.device, dtype=dt)
    active = w > 0

    comps = getattr(mesh, "_cached_components", None)
    if comps is None:
        u_np = mesh.u_idx.detach().cpu().numpy()
        v_np = mesh.v_idx.detach().cpu().numpy()
        act_np = active.detach().cpu().numpy()
        adj: List[List[int]] = [[] for _ in range(mesh.n_v)]
        for u_e, v_e in zip(u_np, v_np):
            adj[int(u_e)].append(int(v_e))
            adj[int(v_e)].append(int(u_e))
        vis = np.zeros(mesh.n_v, dtype=bool)
        comps = []
        for start in range(mesh.n_v):
            if not act_np[start] or vis[start]:
                continue
            stack = [start]
            vis[start] = True
            comp = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    if act_np[nb] and not vis[nb]:
                        vis[nb] = True
                        stack.append(nb)
            comps.append(torch.tensor(comp, dtype=torch.long))
        setattr(mesh, "_cached_components", comps)

    if len(comps) == 1 and comps[0].numel() == mesh.n_v:
        num = (w * rd).sum(dim=-1, keepdim=True)
        den = (w * sig).sum(dim=-1, keepdim=True).clamp_min(1e-30)
        return (rd - (num / den) * sig).to(r.dtype)

    out = torch.zeros_like(rd)
    for idx_cpu in comps:
        idx = idx_cpu.to(device=r.device)
        wc = w[idx]
        rc = rd[..., idx]
        sc = sig[..., idx]
        num = (wc * rc).sum(dim=-1, keepdim=True)
        den = (wc * sc).sum(dim=-1, keepdim=True).clamp_min(1e-30)
        out[..., idx] = rc - (num / den) * sc
    return out.to(r.dtype)
