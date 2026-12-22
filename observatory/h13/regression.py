"""H13 closed-form regressors for one fixed 75-scalar layout.

Ridge and Gaussian KRR see every normalized reading. AKR uses the
Chronos centered kernel ridge solver and convex stacking of leave-one-
response-out predictions at fixed input designs. Its dictionary includes
separate and joint measurement blocks and temporal changes within each
block. Each time series keeps its own column. No cross-modality difference
is interpreted as a time derivative. All hyperparameter grids contain
eight trials. Only source validation relative RMSE selects among trials.
"""
from contextlib import nullcontext

import numpy as np

from chronos import kernel

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # Set the environment's BLAS thread count to one.
    threadpool_limits = None


ARMS = ("Ridge", "KRR", "AKR")


def _array(a, cols, n=None):
    a = np.asarray(a, dtype=float)
    if (a.ndim != 2 or a.shape[1] != cols or not len(a)
            or (n is not None and len(a) != n) or not np.isfinite(a).all()):
        raise ValueError(f"expected finite [N,{cols}] data with matching rows")
    return a


def _features(a):
    pilot = a[:, :50].reshape(-1, 5, 10)
    extra = a[:, 50:].reshape(-1, 5, 5)
    joined = np.concatenate((pilot, extra), axis=2)
    changes = np.diff(joined, axis=1)
    recent = np.hstack((joined[:, -1], changes[:, -1], changes[:, -1]-changes[:, -2]))
    return a, a[:, :50], a[:, 50:], changes.reshape(len(a), -1), recent


def _spatial():
    # Diffusion on the 4 by 4 response grid, including unfiltered output.
    i = np.arange(4)
    dct = np.cos(np.pi*np.outer(i+.5, i)/4)
    dct /= np.linalg.norm(dct, axis=0)
    freq = 2-2*np.cos(np.pi*i/4)
    r = (freq[:, None]+freq).ravel()
    return np.kron(dct, dct), np.stack((np.ones(16), 1/(1+.2*r), 1/(1+2*r), 1/(1+r*r)))


def _scale(y):
    return np.sqrt(np.mean(y*y, axis=1))+.03


def _risk(pred, truth):
    return np.mean(np.sqrt(np.mean((pred-truth)**2, axis=1))/_scale(truth))


def _stack(loo, response, filters):
    # The zero-change predictor is a convex endpoint. In particular AKR
    # can shrink an unreliable constant component, unlike spatial filters.
    stack = np.concatenate([loo, np.zeros_like(loo[:1])])
    denom = _scale(response)[:, None]
    weights = kernel._mix(stack/denom, response/denom, filters)
    return (weights @ filters)[:-1]


def _fit(arm, train, y, val, w):
    basis, filters = _spatial()
    adaptive = arm == "AKR"
    response = y @ basis if adaptive else y
    spectra = {}
    best = np.inf
    for _, width, reg in kernel._params(arm, False):
        if width not in spectra:
            if adaptive:
                specs = [(i, kind, size) for i in range(len(train))
                         for kind, size in (("linear", 1.), ("quadratic", 1.), ("rbf", .75))]
            else:
                specs = [(0, "rbf", width)] if arm == "KRR" else [(0, "linear", 1.)]
            models = []
            for i, kind, size in specs:
                model = kernel._Spectrum(train[i], kind, size)
                models.append((i, model, model.project(response), model.query(val[i])))
            spectra[width] = models
        models = spectra[width]
        if adaptive:
            loo = np.stack([m.loo(proj, reg, response) for _, m, proj, _ in models])
            coeff = _stack(loo, response, filters)
        else:
            coeff = np.ones((1, 16))
        pred = sum(c*m.predict(q, proj, reg) for c, (_, m, proj, q) in zip(coeff, models))
        if adaptive:
            pred = pred @ basis.T
        loss = _risk(pred, w)
        if not np.isfinite(loss):
            raise ValueError("nonfinite validation risk")
        if loss < best:
            best, selected = loss, (models, reg, coeff)

    def predict(features):
        models, penalty, weights = selected
        estimate = sum(c*m.predict(m.query(features[i]), proj, penalty)
                       for c, (i, m, proj, _) in zip(weights, models))
        return estimate @ basis.T if adaptive else estimate

    return predict, best


def fit_predict(train, y, val, w, test):
    """Return three [Ntest,16] predictions in the target normalization."""
    train, val, test = (_array(a, 75) for a in (train, val, test))
    y, w = _array(y, 16, len(train)), _array(w, 16, len(val))
    if len(train) < 3:
        raise ValueError("need at least three training examples")
    context = (threadpool_limits(limits=1, user_api="blas")
               if threadpool_limits is not None else nullcontext())
    with context:
        source, valid = _features(train), _features(val)
        fitted = {arm: _fit(arm, source, y, valid, w)[0] for arm in ARMS}
        query = _features(test)
        result = {arm: fn(query) for arm, fn in fitted.items()}
    if not all(p.shape == (len(test), 16) and np.isfinite(p).all() for p in result.values()):
        raise ValueError("invalid kernel predictions")
    return result
