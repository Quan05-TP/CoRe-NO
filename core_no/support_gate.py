"""Training-fold Mahalanobis support gate and bounded static encoder."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def james_stein_gate(signal, variance, excess, train_scale, gamma0, gamma1, var_floor=0.0):
    """Plug-in scalar shrinkage, conditional on sample signal and excess epistemic risk."""
    var_excess = (variance - var_floor).clamp_min(0.0) if torch.is_tensor(variance) else max(0.0, variance - var_floor)
    risk = gamma0 * var_excess + gamma1 * train_scale * excess**2
    return signal / (signal + risk + 1e-10)


def validation_risks(statistics):
    """Pool masked SSE/counts over all rows and the highest-radius fifth."""
    if np.isscalar(statistics):  # Legacy scalar-only validation callbacks.
        return float(statistics), None
    sse, counts, distance = np.asarray(statistics, dtype=np.float64)
    valid = counts > 0
    sse, counts, distance = sse[valid], counts[valid], distance[valid]
    if not len(sse) or not np.isfinite([sse, counts, distance]).all():
        raise ValueError("Empty or nonfinite validation statistics")
    top = np.argsort(-distance, kind="stable")[:math.ceil(len(distance)/5)]
    return float(sse.sum()/counts.sum()), float(sse[top].sum()/counts[top].sum())


@torch.no_grad()
def calibrate_risk(model, validation_mse, tau_mults=(1.0,), var_floor_mults=(0.0,)):
    """Evaluate a frozen checkpoint on validation profiles. Ties follow grid order."""
    initial = model.risk_coefficients.tolist()
    has_tm = hasattr(model, "tau_mult")
    init_tm = float(model.tau_mult.item()) if has_tm else 1.0
    has_vf = hasattr(model, "var_floor_mult")
    init_vf = float(model.var_floor_mult.item()) if has_vf else 0.0

    def evaluate(pair, tm, vf):
        model.risk_coefficients.copy_(model.risk_coefficients.new_tensor(pair))
        if has_tm:
            model.tau_mult.fill_(float(tm))
        if has_vf:
            model.var_floor_mult.fill_(float(vf))
        mse, tail = validation_risks(validation_mse())
        objective = mse + (0.25 * tail if tail is not None else 0.)
        if not math.isfinite(objective):
            raise ValueError("Nonfinite validation risk in gate calibration")
        return dict(gamma0=pair[0], gamma1=pair[1], tau_mult=float(tm), var_floor_mult=float(vf),
                    val_mse=mse, val_tail_mse=tail, validation_mse=mse, objective=objective)

    was_training = model.training
    model.eval()
    try:
        before = evaluate(initial, init_tm, init_vf)
        # Strict Theorem-2-safe grid: gamma0 >= 0 (excess epistemic probe variance),
        # gamma1 > 0 strictly (guarantees lim_{d_M -> inf} lambda_JS = 0 while
        # preventing ID-tail noise from picking huge gamma1 that crushes moderate OOD).
        tms = tuple(tau_mults) if has_tm else (1.0,)
        vfs = tuple(var_floor_mults) if has_vf else (0.0,)
        rows = [
            evaluate((a, b), tm, vf)
            for tm in tms
            for vf in vfs
            for a in (0., .015625, .0625, .25, 1.)
            for b in (.000625, .0025, .01, .04)
        ]
    finally:
        model.train(was_training)
        model.risk_coefficients.copy_(model.risk_coefficients.new_tensor(initial))
        if has_tm:
            model.tau_mult.fill_(init_tm)
        if has_vf:
            model.var_floor_mult.fill_(init_vf)
    best = min(rows, key=lambda row: row["objective"])
    selected = [best["gamma0"], best["gamma1"]]
    model.risk_coefficients.copy_(model.risk_coefficients.new_tensor(selected))
    if has_tm:
        model.tau_mult.fill_(float(best["tau_mult"]))
    if has_vf:
        model.var_floor_mult.fill_(float(best["var_floor_mult"]))
    report = dict(method="frozen validation-only grid", gamma_before=initial, gamma_after=selected,
                  tau_mult_after=float(best["tau_mult"]),
                  var_floor_mult_after=float(best["var_floor_mult"]),
                  validation_mse_before=before["val_mse"], validation_mse_after=best["val_mse"],
                  baseline=before, candidates=rows, train_residual_mse=float(model.train_residual_mse))
    model.validation = {**getattr(model, "validation", {}), **report}
    return report


def audit_gate_reliability(lam, prior_err, model_err, dM2, entity_ids=None, *, error_weights=None):
    """Audit profile RMSE gains and equally weighted entities. Undefined ranks are null."""
    def array(x, dtype=None):
        if torch.is_tensor(x):
            x = x.detach().cpu().numpy()
        return np.asarray(x, dtype=dtype).reshape(-1)

    lam, prior, error, d2 = [array(x, np.float64)
                             for x in (lam, prior_err, model_err, dM2)]
    if not len(lam) or not all(len(x)==len(lam) for x in (prior, error, d2)):
        raise ValueError("Expected nonempty aligned profile arrays")
    if (not np.isfinite([lam, prior, error, d2]).all() or (d2 < 0).any() or
            (lam < 0).any() or (lam > 1).any() or (prior < 0).any() or (error < 0).any()):
        raise ValueError("Invalid profile statistics")
    radius = np.sqrt(d2)

    def distribution(x):
        keys = ("min","p05","p10","p25","p50","p75","p90","p95","max")
        return dict(zip(keys, np.percentile(x, [0,5,10,25,50,75,90,95,100]).tolist()),
                    mean=float(x.mean()), std=float(x.std()))

    def midranks(x):
        _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts-1)/2)[inverse]

    def correlation(x, y):
        if np.ptp(x)==0 or np.ptp(y)==0:
            return None
        return float(np.corrcoef(midranks(x), midranks(y))[0,1])

    def summarize(l, p, e, r):
        gain = p-e
        # Tied radii stay in one stratum. Empty quartiles remain explicit.
        bins = np.searchsorted(np.quantile(r,[.25,.5,.75]), r)
        strata = []
        for k in range(4):
            keep = bins==k
            strata.append(dict(n=int(keep.sum()), residual_gain=float(gain[keep].mean()) if keep.any() else None))
        return dict(n=len(l), lambda_JS=distribution(l), dM_radius=distribution(r),
                    gain_by_dM_quartile=strata, dM_quartile_edges=np.quantile(r,[0,.25,.5,.75,1]).tolist(),
                    spearman=dict(dM_radius=correlation(1-l,r), prior_err=correlation(1-l,p), residual_gain=correlation(1-l,gain)))

    report = summarize(lam, prior, error, radius)
    if entity_ids is not None:
        ids = array(entity_ids)
        weights = np.ones_like(lam) if error_weights is None else array(error_weights)
        if len(ids)!=len(lam) or len(weights)!=len(ids) or not np.isfinite(weights).all() or (weights<=0).any():
            raise ValueError("Invalid entity ids or profile observation counts")
        order = np.argsort(ids, kind="stable")
        groups = np.split(order, np.flatnonzero(ids[order][1:]!=ids[order][:-1])+1)
        entities = {}
        means = []
        for ix in groups:
            p, e = (float(np.sqrt(np.average(x[ix]**2, weights=weights[ix]))) for x in (prior,error))
            l, r = float(lam[ix].mean()), float(radius[ix].mean())
            entities[str(ids[ix[0]])] = dict(n=len(ix), lambda_JS=distribution(lam[ix]), dM_radius=r,
                                              prior_rmse=p, model_rmse=e, residual_gain=p-e,
                                              spearman_distrust_gain=correlation(1-lam[ix],prior[ix]-error[ix]))
            means.append((l,p,e,r))
        report.update(entities=entities, entity_summary=summarize(*np.asarray(means).T))
    return report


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
