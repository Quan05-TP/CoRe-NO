"""Finite conditional prediction game. Values use per-coordinate squared loss."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class Solution:
    action: np.ndarray
    weights: np.ndarray
    lower: float
    upper: float
    worst: int


def solve(responses, offsets=None, tol=2e-8):
    """Minimize max_i {mse(a, responses[i]) - offsets[i]} over a.

    For every probability vector w the weighted average supplies a lower bound
    after minimizing over a. Evaluating its mean against every response supplies
    an upper bound. Always check both, including for degenerate candidate sets.
    """
    y = np.asarray(responses, dtype=float)
    if y.ndim != 2 or min(y.shape) < 1 or not np.isfinite(y).all():
        raise ValueError("expected a finite nonempty matrix")
    n, d = y.shape
    cost = np.zeros(n) if offsets is None else np.asarray(offsets, dtype=float)
    if cost.shape != (n,) or not np.isfinite(cost).all() or not 0 < tol < 1:
        raise ValueError("invalid game")
    origin = y.mean(axis=0)
    gram = (y-origin) @ (y-origin).T / d
    scale = max(gram.diagonal().max(), np.ptp(cost))
    if scale == 0:
        return Solution(y[0].copy(), np.full(n, 1/n), -cost[0], -cost[0], 0)
    g = gram / scale
    b = g.diagonal() - (cost-cost.min()) / scale
    init = np.full(n, 1/n)
    result = minimize(lambda w: (w @ g @ w - w @ b, 2*g @ w-b), init,
                      jac=True, method="SLSQP", bounds=[(0., 1.)]*n,
                      constraints=[dict(type="eq", fun=lambda w: w.sum()-1.,
                                        jac=lambda w: np.ones_like(w))],
                      options=dict(ftol=5e-14, maxiter=300))
    w = np.maximum(0., result.x) if np.isfinite(result.x).all() else init
    if not w.sum():
        w = init
    w /= w.sum()
    # Pairwise Frank-Wolfe polishing. The gap, not an optimizer status,
    # decides whether the returned distribution is sufficiently accurate.
    for _ in range(2001):
        gradient = b - 2*g @ w
        j = int(gradient.argmax())
        if gradient[j] - gradient @ w <= tol:
            break
        k = int(np.where(w > 0, gradient, np.inf).argmin())
        den = 2*(g[j,j]+g[k,k]-2*g[j,k])
        step = min(w[k], (gradient[j]-gradient[k])/den) if den > 0 else w[k]
        w[k] -= step
        w[j] += step
    w /= w.sum()
    center = origin + w @ (y-origin)
    risks = np.mean((y-center)**2, axis=1)-cost
    lower, upper = float(w @ risks), float(risks.max())
    if not np.isfinite([lower, upper]).all() or upper-lower > 2*tol*scale + 1e-13:
        raise ArithmeticError("uncertified minimax objective")
    return Solution(center, w, lower, upper, int(risks.argmax()))


def robust(y, anchor, challengers):
    """Compete against the best action for each support point, including anchor.

    Use the candidate only while it dominates the anchor on every hypothesis.
    If the many-control problem conflicts, solve the one-control game afresh.
    """
    y, anchor = np.asarray(y, float), np.asarray(anchor, float)
    actions = np.vstack((anchor[None], np.asarray(challengers, float).reshape(-1, len(anchor))))
    err = ((y[:, None]-actions[None])**2).mean(2)
    game = solve(y, err.min(1))
    def excess(x):
        return np.max(((y-x)**2).mean(1)-err[:, 0])
    blocked = bool(excess(game.action) > 0.)
    actual = solve(y, err[:, 0]) if blocked else game
    action = anchor.copy() if excess(actual.action) > 0. else actual.action
    return action, dict(regret_lower=game.lower, regret_upper=game.upper,
                        conflict=game.lower > 0, fallback=blocked,
                        guaranteed_gain=float(-excess(action)),
                        gap=actual.upper-actual.lower)
