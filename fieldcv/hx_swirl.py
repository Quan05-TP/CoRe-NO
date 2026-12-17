"""HX pressure and velocity continuation on a shared, unlabeled query mesh.

HX-specific exploratory priors. The complete query cloud is an input, so
calling this on an arbitrary subset of nodes is a different experiment.
Nothing is inferred from other target objects or any target field values.
"""
import numpy as np

from . import hx_deficit
from .hxldc_operator import driver_fit
from .continuation import kriging


PRIMARY = "head"
ARMS = (PRIMARY, "mirror", "split_kernel", "wall_only", "centrifugal",
        "no_layer", "shuffled_speed", "split_head_zero")


def gap(points):
    """Identify a slit across the central 75% of the tangential coordinate.

    Work in radius units. Excluding the two tails allows a finite insert
    to end near the edge of the observation window. Only coordinates enter.
    """
    scores = []
    for j in (0, 1):
        v = np.abs(points[:, 1-j])
        u = np.unique(points[v <= np.quantile(v, .75), j])
        if len(u) < 8:
            continue
        spacing = np.diff(u)
        i = spacing.argmax()
        lo, hi = u[i:i+2]
        # Exclude an empty strip outside the mesh.
        if i < 2 or i+3 >= len(u):
            continue
        sign = 1 if lo+hi >= 0 else -1
        left, right = sorted([sign*lo, sign*hi])
        scores.append(dict(axis=j, sign=sign, left=float(left), right=float(right),
                           contrast=float(spacing[i]/np.median(spacing)),
                           extent=float(v.max())))
    if not scores:
        raise ValueError("no internal query gap")
    result = max(scores, key=lambda x: x["contrast"])
    if result["contrast"] < 12. or result["extent"] <= 0:
        raise ValueError("insufficient evidence for an HX insert")
    return result


def frame(q, geo):
    j = geo["axis"]
    return np.column_stack((geo["sign"]*q[:, j], q[:, 1-j]))


def speed_factor(b, geo):
    """Smooth no-slip transition with length determined by detected thickness."""
    left, right = geo["left"], geo["right"]
    distance = np.maximum(left-b[:, 0], b[:, 0]-right).clip(0.)
    return np.tanh(np.sqrt(2.)*distance/(right-left))


def rigid_rotation(a, values):
    """Best planar rigid rotation plus translation over both axis orderings.

    In a true rigid rotation, inferred pressure is quadratic in radius
    about the velocity zero. Return the most favorable velocity R² across
    axis order and sign, then constrain pressure curvature to be positive.
    This is a falsifiable control, not a reconstruction of 3-D momentum.
    """
    x = a-a.mean(0)
    tangent = np.column_stack((-x[:, 1], x[:, 0]))
    candidates = []
    for swap in (False, True):
        for sign in (1., -1.):
            uv = values[:, 1:3] if not swap else values[:, 1:3][:, ::-1]
            uv = uv*[1., sign]
            mean = uv.mean(0)
            omega = float(np.sum(tangent*(uv-mean))/np.sum(x*x))
            loss = np.sum((uv-mean-omega*tangent)**2)
            r2 = float(1.-loss/max(np.sum((uv-mean)**2), 1.e-20))
            candidates.append((r2, omega, mean))
    r2, omega, mean = max(candidates, key=lambda v: v[0])
    # Compute |U(x)|^2 directly to avoid division by an ill-identified omega.
    origin = a.mean(0)

    def kinetic(points):
        x = points-origin
        v = mean + omega*np.column_stack((-x[:, 1], x[:, 0]))
        return .5*np.square(v).sum(1)

    return kinetic, r2


def _back_features(a, right):
    d = a[:, 0]-right
    s = a[:, 1]**2
    return np.column_stack((np.ones(len(a)), d, s, d*d, d*s))


def split_kernel(a, b, p, left, right):
    """Compare a pressure-only kernel with identical barrier and velocity layer."""
    out = np.empty((len(p), len(b)))
    for wide in (True, False):
        keep = a[:, 0] < left if wide else a[:, 0] > right
        use = (b[:, 0] < (left+right)*.5) == wide
        # Mirror parity is shared with the broad-side head continuation.
        u, v = a[keep].copy(), b[use].copy()
        u[:, 1] = np.abs(u[:, 1])
        v[:, 1] = np.abs(v[:, 1])
        out[:, use] = kriging(u, v, p[:, keep].T, ("raw", "m32", .35, .005))[0].T
    return out


def _transfer(a, b, velocity, pressure, bg, geo, arm):
    """Stagnation-head hypothesis and equal-geometry controls.

    Fit an effective pressure/kinetic-energy slope on the fastest exterior
    probes. It is an empirical conversion factor, not a material density.
    """
    left, right = geo["left"], geo["right"]
    wide = a[:, 0] < left
    narrow = a[:, 0] > right
    target_narrow = b[:, 0] > (left+right)*.5
    if narrow.sum() < 5 or wide.sum() < 5:
        raise ValueError("need observations on both sides of the inferred insert")
    if arm == "split_kernel":
        return split_kernel(a, b, pressure, left, right), {}
    # The narrow side has no pressure labels on the internal boundary.
    # Extrapolate a low-order even polynomial from the exterior fluid only.
    X = _back_features(a[narrow], right)
    Z = _back_features(b, right)
    coef, _, rank, _ = np.linalg.lstsq(X, pressure[:, narrow].T, rcond=1.e-7)
    if rank != X.shape[1]:
        raise ValueError("singular narrow-side design")
    back = (Z@coef).T
    info = dict(narrow_sites=int(narrow.sum()), wide_sites=int(wide.sum()))
    if arm == "mirror":
        # Pressure-only comparator. Anchor at the exterior probe closest
        # to the opposite half-radius. Reflect the observed pressure drop.
        d = np.linalg.norm(a-[-.5, 0.], axis=1)
        site = np.full(len(pressure), np.where(wide, d, np.inf).argmin())
        entry = pressure[:, site[0]]
        recovery = np.maximum(0., entry-pressure[:, narrow].min(1))
    else:
        if arm == "shuffled_speed":
            # Fixed cyclic misregistration in lexicographic geometric order.
            ids = np.lexsort((a[:, 1], a[:, 0]))
            vel = velocity.copy()
            vel[:, ids] = velocity[:, np.roll(ids, len(ids)//2)]
            velocity = vel
        kinetic = .5*np.square(velocity).sum(2)
        site = np.where(wide, kinetic, -np.inf).argmax(1)
        rows = np.arange(len(pressure))
        entry = pressure[rows, site]
        # Approximately sqrt(total sites) fastest paths, including both sides.
        count = int(np.sqrt(geo["n_support"]))
        ids = np.argsort(-kinetic, axis=1, kind="stable")[:, :count]
        h = np.take_along_axis(kinetic, ids, axis=1)
        p = np.take_along_axis(pressure, ids, axis=1)
        h, p = h-h.mean(1, keepdims=True), p-p.mean(1, keepdims=True)
        slope = (-(h*p).sum(1)/np.square(h).sum(1).clip(1.e-12)).clip(0.)
        recovery = slope*kinetic[rows, site]
        info.update(slope=slope.tolist(), fast_count=count,
                    fast_r2=(1.-np.square(p+slope[:, None]*h).sum(1)/
                             np.square(p).sum(1).clip(1.e-12)).tolist())
        if arm == "split_head_zero":
            recovery = np.zeros_like(recovery)
    # Quadratic pressure recovery is the lowest even acceleration term.
    # Weight it down toward the ends, where the slit ceases to be present.
    source = a[site, 0, None]
    xi = ((b[:, 0]-source)/(left-source)).clip(0., 1.)
    taper = (1.-np.square(b[:, 1]/geo["extent"])).clip(0., 1.)
    front = bg+taper*(entry[:, None]+recovery[:, None]*xi**2-bg)
    info.update(incident_pressure=entry.tolist(), increment=recovery.tolist())
    return np.where(target_narrow, back, front), info


def predict(s, z, arm=PRIMARY):
    """Return (predictions, diagnostics) for complete HX reference/query panels.

    Shared target coordinates are used as a set. Each target's available
    external drive is consumed independently. Sensor or field input on a
    target is forbidden. All shape priors are fixed before the audit.
    """
    if arm not in ARMS:
        raise ValueError("unknown HX arm")
    if (set(z) != {"x", "xm", "q", "w", "sx", "sy"} or z["sy"].size or
            z["sx"].size or not (z["w"] > 0).all() or
            not np.all(z["q"] == z["q"][0]) or not np.all(s["q"] == s["q"][0])):
        raise ValueError("expected common HX geometry and no target readings")
    result, _ = hx_deficit.predict(s, z, mode=False)
    b = 2.*z["q"][0].astype(float)-1.
    geo = gap(b)
    b = frame(b, geo)
    info = dict(arm=arm, gap=geo)
    if arm != "no_layer":
        result[:, :, 1:] *= speed_factor(b, geo)[None, :, None]
    if arm == "wall_only":
        return result, info
    q, _, source = driver_fit(s, z, trace=True)
    geo["n_support"] = len(q)
    sites = 2.*q.astype(float)-1.
    bulk = np.linalg.norm(sites, axis=1) < .996
    a = frame(sites[bulk], geo)
    values = source[1, len(s["x"]):][:, bulk]
    if arm == "centrifugal":
        diagnostics = []
        for i, v in enumerate(values):
            f, r2 = rigid_rotation(a, v)
            h = f(a)
            k = h-h.mean()
            slope = max(0., k@v[:, 0]/max(k@k, 1.e-12))
            result[i, :, 0] = v[:, 0].mean()+slope*(f(b)-h.mean())
            diagnostics.append(r2)
        info.update(rigid_r2=diagnostics)
    else:
        result[:, :, 0], diag = _transfer(a, b, values[:, :, 1:], values[:, :, 0],
                                         result[:, :, 0], geo, arm)
        info.update(diag)
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite HX field")
    return result, info
