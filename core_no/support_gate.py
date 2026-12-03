"""Training-fold Mahalanobis support gate and bounded static encoder."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def james_stein_gate(signal, variance, excess, train_scale, gamma0, gamma1):
    """Plug-in scalar shrinkage, conditional on sample signal and estimated risk."""
    risk = gamma0*variance + gamma1*train_scale*excess**2
    return signal/(signal + risk + 1e-10)


@torch.no_grad()
def calibrate_risk(model, validation_mse):
    """Select from a fixed positive-risk grid using the frozen validation checkpoint."""
    initial = model.risk_coefficients.tolist()
    candidates = [initial, *([a,b] for a in (.015625,.0625,.25) for b in (.000625,.0025,.01))]
    risks = []
    for a,b in dict.fromkeys(map(tuple,candidates)):
        model.risk_coefficients.copy_(model.risk_coefficients.new_tensor([a,b]))
        risk = float(validation_mse())
        if not math.isfinite(risk):
            raise ValueError("Nonfinite validation risk in gate calibration")
        risks.append(dict(gamma0=a,gamma1=b,validation_mse=risk))
    best = min(risks,key=lambda row:row["validation_mse"])
    selected = [best["gamma0"],best["gamma1"]]
    model.risk_coefficients.copy_(model.risk_coefficients.new_tensor(selected))
    return dict(method="frozen checkpoint, validation-only grid",gamma_before=initial,gamma_after=selected,
                validation_mse_before=risks[0]["validation_mse"],validation_mse_after=best["validation_mse"],
                candidates=risks,train_residual_mse=float(model.train_residual_mse))


class RegularizedMahalanobisSupportGate(nn.Module):
    """Distance-aware support gate fitted strictly on training-fold invariant summaries.

    Default `mode='radius'` uses the 1-Lipschitz Mahalanobis radius d_M(z) = sqrt(d_M^2(z)):
      lambda(z) = exp(-beta * ReLU(d_M(z) - sqrt(tau)))  in (0, 1]
    which strictly preserves Theorem 2 (lambda == 1 inside S_tau, exponential far-OOD decay to 0)
    while retaining transferable physics-residual corrections under moderate structured OOD shifts!
    """

    def __init__(self, dim: int, eta: float = 0.05, quantile: float = 0.95, beta: float = 0.35, mode: str = "radius"):
        super().__init__()
        self.dim = dim
        self.eta = float(eta)
        self.quantile = float(quantile)
        if mode not in ("radius", "squared", "sq") or eta <= 0 or beta <= 0 or not 0 < quantile < 1:
            raise ValueError("Invalid Mahalanobis gate configuration")
        self.mode = mode
        self.register_buffer("gate_settings",torch.tensor([int(mode!="radius"),eta,quantile],dtype=torch.float64))
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.register_buffer("inv_cov", torch.eye(dim))
        self.register_buffer("tau", torch.tensor(1.5))
        self.register_buffer("beta", torch.tensor(float(beta)))
        self.register_buffer("is_fitted", torch.tensor(False))
        self._fitted = False

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        key = prefix+"gate_settings"
        if key not in state_dict:
            # Legacy state did not encode geometry; retain the explicitly
            # constructed configuration and load its fitted statistics.
            state_dict[key] = self.gate_settings.clone()
        super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)
        squared,self.eta,self.quantile = self.gate_settings.tolist()
        self.mode = "squared" if squared else "radius"
        self._fitted = bool(self.is_fitted.item())

    @torch.no_grad()
    def fit(self, z_train: torch.Tensor, beta: float | None = None) -> dict[str, float]:
        """Fit regularized empirical mean, whitened covariance inverse, and quantile threshold
        strictly on training-fold invariant feature matrix z_train: (N, D).
        """
        z = z_train.detach().to(dtype=torch.float64)
        N, D = z.shape
        assert D == self.dim, f"Expected dim={self.dim}, got {D}"
        mu = z.mean(dim=0)
        # Scale with safe floor so zero-variance features map cleanly to 0 without exploding!
        raw_std = z.std(dim=0, unbiased=False)
        scale = torch.where(raw_std > 1e-4, raw_std, torch.ones_like(raw_std))
        zn = (z - mu) / scale  # zero-var columns stay identically 0, OOD shifts scaled by 1.0!

        cov = (zn.T @ zn) / max(N, 1)
        # Enforce exact symmetry + eigenvalue floor eta > 0
        cov = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(cov)
        evals_reg = evals.clamp_min(0.0) + self.eta
        inv_cov = (evecs * (1.0 / evals_reg).unsqueeze(0)) @ evecs.T
        inv_cov = 0.5 * (inv_cov + inv_cov.T)

        # Dimension-normalized squared Mahalanobis distance on training data
        diff = zn
        d2 = (diff @ inv_cov * diff).sum(dim=-1) / float(D)
        tau = torch.quantile(d2.clamp_min(0.0), self.quantile)

        self.mu.copy_(mu.to(self.mu.dtype))
        self.scale.copy_(scale.to(self.scale.dtype))
        self.inv_cov.copy_(inv_cov.to(self.inv_cov.dtype))
        self.tau.copy_(tau.to(self.tau.dtype))
        if beta is not None:
            self.beta.copy_(torch.tensor(float(beta), device=self.beta.device, dtype=self.beta.dtype))
        self.is_fitted.fill_(True)
        self._fitted = True
        return {
            "tau": float(tau.item()),
            "train_d2_mean": float(d2.mean().item()),
            "train_d2_p95": float(tau.item()),
            "min_eig_reg": float(evals_reg.min().item()),
            "max_eig_reg": float(evals_reg.max().item()),
        }

    def set_beta(self, beta: float):
        self.beta.fill_(float(beta))

    def mahalanobis_sq(self, z: torch.Tensor) -> torch.Tensor:
        """Return dimension-normalized squared Mahalanobis distance d_M^2(z): (B, 1)."""
        zf = z.float()
        zn = (zf - self.mu.float()) / self.scale.float()
        d2 = (zn @ self.inv_cov.float() * zn).sum(dim=-1, keepdim=True) / float(self.dim)
        return d2.clamp_min(0.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return support trust gate lambda(z) in (0, 1], shape (B, 1)."""
        if not self._fitted and not bool(self.is_fitted.item()):
            return torch.ones((z.shape[0], 1), device=z.device, dtype=z.dtype)
        d2 = self.mahalanobis_sq(z)
        if self.mode == "radius":
            d = torch.sqrt(d2)
            tau_r = torch.sqrt(self.tau.float().clamp_min(0))
            excess = F.relu(d - tau_r)
        else:
            excess = F.relu(d2 - self.tau.float())
        lam = torch.exp(-self.beta.float() * excess).clamp(0.0, 1.0)
        return lam.to(z.dtype)


class BoundedFeatureNormalizer(nn.Module):
    """Train-fold population statistics with smooth saturation at ±bound_sigma."""

    def __init__(self, st_dim: int, std_floor: float = 0.25, bound_sigma: float = 6.0):
        super().__init__()
        self.std_floor = float(std_floor)
        self.bound_sigma = float(bound_sigma)
        self.register_buffer("mu", torch.zeros(st_dim))
        self.register_buffer("sd", torch.ones(st_dim))

    @torch.no_grad()
    def fit_stats(self, st_train: torch.Tensor):
        st_f = st_train.detach().float()
        if st_f.ndim != 2 or st_f.shape[0] == 0 or st_f.shape[1:] != self.mu.shape:
            raise ValueError(f"Expected a nonempty training matrix with {self.mu.numel()} features")
        mu = st_f.mean(dim=0)
        sd = st_f.std(dim=0, unbiased=False)
        # Critical fix: constant/near-constant features keep scale >= std_floor (never 1e-3!)
        sd = torch.where(sd > 1e-4, sd.clamp_min(self.std_floor), torch.ones_like(sd))
        self.mu.copy_(mu.to(self.mu.dtype))
        self.sd.copy_(sd.to(self.sd.dtype))

    def forward(self, st: torch.Tensor, use_smooth_bound: bool = True) -> torch.Tensor:
        z = (st - self.mu) / self.sd
        if use_smooth_bound:
            z = self.bound_sigma * torch.tanh(z / self.bound_sigma)
        return z


class SafeInvariantStaticEncoder(BoundedFeatureNormalizer):
    def __init__(self, st_dim: int, d_model: int, std_floor: float = 0.25, bound_sigma: float = 6.0):
        super().__init__(st_dim, std_floor, bound_sigma)
        self.net = nn.Sequential(
            nn.Linear(st_dim, d_model), nn.LayerNorm(d_model), nn.GELU(),
            nn.Linear(d_model, d_model), nn.LayerNorm(d_model),
        )

    def forward(self, st: torch.Tensor, use_smooth_bound: bool = True) -> torch.Tensor:
        return self.net(super().forward(st, use_smooth_bound))


DEFAULT_GATE = dict(support_mode="radius", support_beta=0.35, support_eta=0.05, support_quantile=0.95)


def add_gate_arguments(parser):
    for key, default in DEFAULT_GATE.items():
        parser.add_argument("--" + key, default=default, type=type(default))


def gate_config(args):
    return {key: getattr(args, key) for key in DEFAULT_GATE}
