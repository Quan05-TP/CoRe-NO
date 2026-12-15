"""Frozen, read-only scoring. No target outcomes enter a model or acquisition policy.

All ordinary main panels use every eligible location. Refinement-only panels
use 1,024 stratified quadrature points per case to bound 1024² output costs.
Additional sensor/rank views use 32 deterministic groups per stratum, one
history window per trajectory, both worlds of each pair, and 256 positions.
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .episodes import Cases, domains, identity, pack, reveal, scales, select_support, support, uniform


FIELDS = ["task","layer","view","context","group","entity","rmse","physical","deep",
          "channel0","channel1","channel2","channel3","coverage","width","crps","seconds",
          "physical0","physical1","physical2","physical3","points","policy","sites",
          "null_floor_mse","peak_distance","mean_bias","uncertainty","gain_observed",
          "gain_expected","gain_negative","peak_mem_mb","field_drift","mse"]
TWIN = {"Darcy", "Transport"}
SENSORS = {"AR", "CY", *TWIN}
COUNTS = (0, 1, 2, 4, 8, 16)
Z90 = 1.6448536269514722


def _seed(*parts):
    return int.from_bytes(hashlib.sha256(str(parts).encode()).digest()[:8], "little")


def _slice(r, ix):
    return {k: v[ix] if k in ("q", "w", "y", "y8") else v for k, v in r.items()}


def _thin(r, n):
    if len(r["q"]) <= n:
        return r
    # Stratified probability-proportional-to-area quadrature. Common across
    # models and both members of a pair. Never condition on actual field values.
    cdf = np.cumsum(r["w"], dtype=np.float64)
    rnd = np.random.default_rng(_seed(str(r["group"]), n))
    ix = np.searchsorted(cdf, (np.arange(n)+rnd.random(n))*cdf[-1]/n)
    return dict(_slice(r, ix), w=np.ones(n, "f"))


def _layer(r):
    return str(r.get("layer", "main"))


def _batches(rows, max_points=32768, max_cases=16):
    batch, longest = [], 0
    for r in rows:
        length = len(r["q"])
        if batch and (len(batch)>=max_cases or (len(batch)+1)*max(longest,length)>max_points):
            yield batch
            batch, longest = [], 0
        batch.append(r)
        longest = max(longest, length)
    if batch:
        yield batch


def _depth(rows, b, task):
    """Distance to available support, before revealing particular values."""
    q, x = b["q"], b["x"][..., :2]
    if task=="Lake":
        distance = q[..., 1]
    elif task=="LDC":
        distance = 1.-q[..., 1]  # lid, not the input time coordinate
    elif task=="HX":
        distance = .5 - (q-.5).norm(dim=-1)  # circular cross-section
    elif task in TWIN:
        distance = torch.minimum(q[..., 0], 1.-q[..., 0])
    else:
        scale = q.new_tensor([8.,4.] if task=="AR" else [1.,1.])
        x = x.masked_fill(~b["xm"][..., None], 100.)
        distance = torch.cat([torch.cdist(s*scale, x*scale).amin(-1)
                              for s in q.split(4096, 1)], 1)
    ix = distance.argsort(dim=1, descending=True)
    weights = b["w"].gather(1, ix)
    retain = weights.cumsum(1)-weights < .25
    return torch.zeros_like(retain).scatter_(1, ix, retain)


def _sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def _infer(model, batch, readings, mask, acquire=False, shared=False, **overrides):
    b = reveal(batch, readings, mask, acquisition=acquire)
    b.update(overrides)
    dev, size = b["q"].device, len(readings)
    _sync(dev)
    if dev.type=="cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    start = time.perf_counter()
    means, variances, gain = [], [], None
    # Never tile acquisition: the gain is an integral over all requested sites.
    n = b["q"].size(1)
    width = n if acquire else max(1, 32768//size)
    for i in range(0, n, width):
        sub = dict(b, q=b["q"][:,i:i+width], w=b["w"][:,i:i+width])
        pred = model(sub)
        means.append(pred["mean"].float())
        if "var" in pred:
            variances.append(pred["var"].float())
        if acquire:
            gain = pred.get("shared_gain" if shared else "gain")
        del pred
    mu = torch.cat(means, 1)
    var = torch.cat(variances, 1) if variances else None
    _sync(dev)
    seconds = (time.perf_counter()-start)/size
    mem = torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=="cuda" else 0.
    return mu, var, gain, seconds, mem


def _point_scale(model, data, stats, ctx, device, smoke):
    """Per-channel residual RMS fitted only on fixed validation cases."""
    count = min(len(data), 4 if smoke else 128)
    order = np.linspace(0, len(data)-1, count, dtype=int)
    accum = torch.zeros(4, device=device)
    for rows in _batches((_thin(data[int(i)], 256) for i in order)):
        b, y, sy = pack(rows, stats, ctx, device)
        mu, var, *_ = _infer(model, b, sy, uniform(sy))
        if var is not None:
            return None
        accum += ((y-mu).square()*b["w"][..., None]).sum((0,1))
    return (accum/count).clamp_min(1.e-10)


def _mse(b, delta):
    return ((delta.square()*b["w"][..., None]).sum(1)*b["cm"]).sum(1)/b["cm"].sum(1)


class Panel:
    def __init__(self, rows, task, context, stats, ctx, scale, calibration, device, writer):
        self.b, self.y, self.sy = pack(rows, stats, ctx, device)
        self.rows, self.writer = rows, writer
        self.task, self.context = task, context
        self.scale = torch.tensor(np.pad(scale, (0,4-len(scale)), constant_values=1),
                                  device=device, dtype=torch.float32).clamp_min(1.e-7)
        self.factor = self.b["ystd"]/self.scale
        self.deep = _depth(rows, self.b, task)
        self.calibration = calibration
        self.channels = len(scale)

    def emit(self, view, prediction, mask, policy="", extras=None, target=None):
        mu, var, _, seconds, mem = prediction
        b, c = self.b, self.channels
        if target is None:
            target = self.y
        phys = (mu-target)*b["ystd"][:, None]
        d = phys/self.scale
        w = b["w"][..., None]
        deep = w*self.deep[..., None]
        mse = (w*d.square()).sum(1)
        pmse = (w*phys.square()).sum(1)
        values = {"rmse": mse[:, :c].mean(-1).sqrt(), "mse":mse[:, :c].mean(-1),
                  "physical": pmse[:, :c].mean(-1).sqrt(),
                  "deep": ((deep*d[..., :c].square()).sum(1).mean(-1)
                           /deep.sum(1).squeeze(-1).clamp_min(1e-12)).sqrt(),
                  "mean_bias": ((w*d[..., :c]).sum(1)).abs().mean(-1)}
        for i in range(c):
            values[f"channel{i}"] = mse[:, i].sqrt()
            values[f"physical{i}"] = pmse[:, i].sqrt()
        if self.task=="Transport":
            def peak(v):
                idx = v[..., 0].masked_fill(w[..., 0]<=0, -torch.inf).argmax(-1)
                return b["q"][torch.arange(len(idx), device=idx.device), idx]
            values["peak_distance"] = (peak(mu)-peak(target)).norm(dim=-1)
        mode = "none"
        if var is None and self.calibration is not None:
            var = self.calibration[None, None].expand_as(mu)
            mode = "validation_rms"
        elif var is not None:
            mode = "moment_gaussian"
        if var is not None:
            sd = (var.clamp_min(1e-12).sqrt()*self.factor[:, None])[..., :c]
            z = d[..., :c]/sd
            crps = sd*(z*torch.erf(z/math.sqrt(2.)) + math.sqrt(2./math.pi)*(-.5*z.square()).exp()
                       -1./math.sqrt(math.pi))
            values["crps"] = (w*crps).sum(1).mean(1)
            values["coverage"] = (w*(z.abs()<=Z90)).sum(1).mean(1)
            values["width"] = 2*Z90*(w*sd).sum(1).mean(1)
        if extras:
            values.update(extras)
        result = torch.stack(list(values.values()), 1).cpu().numpy()
        if not np.isfinite(result).all():
            raise ArithmeticError(f"{self.task}: invalid prediction/interval at {view}")
        sites = mask.cpu().numpy()
        for r, estimates, chosen in zip(self.rows, result, sites):
            self.writer.writerow(dict(task=self.task, layer=_layer(r), view=view,
                context=self.context, group=str(r["group"]), entity=str(r.get("entity",r["group"])),
                points=len(r["q"]), seconds=seconds, peak_mem_mb=mem, policy=policy,
                uncertainty=mode, sites="|".join(map(str,np.flatnonzero(chosen))),
                **dict(zip(values, estimates.tolist()))))


def _gp_order(panel):
    """Geometry-only RBF integrated posterior variance minimization."""
    b = panel.b
    sx = b["sx"]
    scale = sx.new_tensor([8.,4.] if panel.task=="AR" else [1.,1.])
    def kernel(a, c):
        return torch.exp(-.5*(torch.cdist(a*scale, c*scale)/.18).square())
    K = kernel(sx, sx)
    U = kernel(b["q"], sx)
    candidates = torch.zeros_like(sx[..., 0], dtype=torch.bool)
    order = []
    idx = torch.arange(len(sx), device=sx.device)
    for _ in range(16):
        var = K.diagonal(dim1=-2, dim2=-1).clamp_min(0) + .01
        utility = (U.square()*b["w"][..., None]).sum(1)/var
        pick = utility.masked_fill(candidates, -torch.inf).argmax(1)
        candidates[idx, pick] = True
        order.append(pick)
        basis = K[idx, pick]/var[idx, pick, None]
        U = U - U[idx, :, pick, None]*basis[:, None]
        K = K - K[idx, :, pick, None]*basis[:, None]
    return torch.stack(order, 1)


def _greedy(train, stats):
    """Fixed, training-only sensor order from sparse source-field moments.

    Greedily reduce integrated variance over four spatial moments/channel;
    candidate histories use mean, endpoint and trend, not target measurements.
    """
    ym, ys, sm, ss = stats
    signal, target = [], []
    for i in np.linspace(0, len(train)-1, min(1024, len(train)), dtype=int):
        r = train[int(i)]
        x, y = r["q"].T
        z = (r["y"]-ym)/ys
        w = r["w"]/r["w"].sum()
        target.append(np.stack([np.ones_like(x), x, y, x*y]) @ (w[:,None]*z))
        u = (r["sy"]-sm)/ss
        if u.shape[1]>1:
            u = np.column_stack([u.mean(1), u[:, -1], u[:, -1]-u[:, 0]])
        signal.append(u)
    X = np.stack(signal)
    U = np.stack(target).reshape(len(X), -1)
    d, k = X.shape[-1], X.shape[1]
    S = np.cov(np.column_stack((X.reshape(len(X), -1), U)).T)
    order = []
    for _ in range(16):
        score = np.full(k, -np.inf)
        for j in set(range(k))-set(order):
            sl = slice(j*d, (j+1)*d)
            obs = S[sl, k*d:]
            score[j] = (obs*np.linalg.solve(S[sl,sl]+.01*np.eye(d), obs)).sum()
        j = int(score.argmax())
        order.append(j)
        sl = slice(j*d, (j+1)*d)
        S -= S[:,sl] @ np.linalg.solve(S[sl,sl]+.01*np.eye(d), S[sl,:])
    return order


def _acquire(panel, model, greedy, compare_head):
    b, sy = panel.b, panel.sy
    B, k = sy.shape[:2]
    dev = sy.device
    gp = _gp_order(panel)
    if k < 16:
        raise ValueError("sensor protocol requires at least 16 independent locations")
    random_orders, noises = [], []
    for r in panel.rows:
        rng = np.random.default_rng(_seed("acquisition", panel.task, str(r["group"])))
        random_orders.append(rng.permutation(k))
        noises.append(rng.standard_normal((k,32)).astype("f"))
    orders = {"random":torch.as_tensor(np.stack(random_orders), device=dev, dtype=torch.long),
              "gp":gp, "greedy":torch.as_tensor(greedy, device=dev).expand(B, -1)}
    main = uniform(sy)
    for n in COUNTS:
        mask = uniform(sy,n)
        panel.emit(f"uniform{n}", _infer(model, b, sy, mask), mask, "uniform")
        if n==0:
            continue
        for name, order in orders.items():
            mask = torch.zeros_like(main).scatter_(1, order[:, :n], True)
            panel.emit(f"{name}{n}", _infer(model,b,sy,mask), mask, name)
    noise = torch.as_tensor(np.stack(noises), device=dev)*b["tm"][:,None]
    for pct in (1, 5):
        noisy = sy + .01*pct*noise
        panel.emit(f"noise{pct}", _infer(model,b,noisy,main), main, "uniform")
    half = main.clone()
    half[:, :k//2] = False
    panel.emit("half_outage", _infer(model,b,sy,half), half, "uniform")
    _trajectory(panel, model, gp, shared=False)
    # Native uncertainty and learned value regression are distinct on these
    # methods. For all other neural comparators active already uses this head.
    if compare_head:
        _trajectory(panel, model, gp, shared=True)


def _trajectory(panel, model, gp, shared):
    # Only chosen readings can be used at each step. Compare observed and
    # predicted one-step gains, including negative realized values.
    b, sy = panel.b, panel.sy
    mask = uniform(sy, 0)
    prefix = "shared" if shared else "active"
    prev, expected, policy = None, None, "none"
    elapsed = peak = 0.
    for n in range(17):
        result = _infer(model,b,sy,mask,acquire=n<16,shared=shared)
        mu, var, gain, seconds, mem = result
        if shared and n==0 and gain is None:
            return
        elapsed, peak = elapsed + seconds, max(peak,mem)
        current = _mse(b, (mu-panel.y)*panel.factor[:, None])
        extra = {}
        if prev is not None:
            extra.update(gain_observed=prev-current, gain_negative=(prev<current).float())
            if expected is not None:
                extra["gain_expected"] = expected
        panel.emit(f"{prefix}{n}", (mu,var,gain,elapsed,peak), mask, policy, extra)
        prev = current
        if n==16:
            break
        if gain is None:
            policy = "gp_fallback"
            pick = gp[:, n:n+1]
            expected = None
        else:
            policy = "shared_head" if shared else "model"
            available = gain.float().masked_fill(mask, -torch.inf)
            pick = available.argmax(1, keepdim=True)
            expected = available.gather(1,pick).squeeze(1)
            if not torch.isfinite(expected).all():
                raise ArithmeticError("non-finite active sensor score")
        mask = mask.scatter(1,pick,True)


def _diagnostics(panel, model):
    b, sy = panel.b, panel.sy
    mask = uniform(sy)
    reference = _infer(model, b, sy, mask)[0]

    def emit(view, prediction):
        delta = (prediction[0]-reference)*panel.factor[:, None]
        panel.emit(view,prediction,mask,extras={"field_drift":_mse(b,delta).sqrt()})

    for r in (4,8,12,16,20):
        prediction = _infer(model,b,sy,mask,fixed_rank=r)
        emit(f"rank{r}",prediction)
    swapped = _infer(model,b,sy,mask,swap_partition=True)
    emit("swap_partition",swapped)
    if sy.size(1):
        # Reverse token enumeration, retaining *the same* observed sites.
        rev = dict(b, sx=b["sx"].flip(1))
        order = _infer(model, rev, sy.flip(1), mask.flip(1))
        emit("reverse_sites",order)


def _collect(pool, r, task, limit):
    """Keep exactly the smallest hash-ranked groups, never inspect their errors."""
    layer = _layer(r)
    if "_mesh" in layer or layer=="null":
        return
    bucket = pool.setdefault(layer, {})
    key = _seed("subset", task, str(r["group"]))
    if key not in bucket and len(bucket)>=limit:
        highest = max(bucket)
        if key>highest:
            return
        del bucket[highest]
    if key in bucket and task not in TWIN:
        return
    bucket.setdefault(key, []).append(_thin(r, 256))


def _main(panel, model):
    b, sy = panel.b, panel.sy
    mask = uniform(sy)
    prediction = _infer(model, b, sy, mask)
    extra = {}
    if _layer(panel.rows[0])=="null":
        # Require identical public queries, public sensors, and predictions for
        # both worlds *before* comparing risk with the squared-error lower bound.
        if len(panel.rows)%2 or not all(str(a["group"])==str(c["group"])
                for a,c in zip(panel.rows[::2],panel.rows[1::2])):
            raise ValueError("isolated-cavity pair broken")
        for x in (b["q"], b["x"], b["sx"], sy):
            if not torch.equal(x[::2],x[1::2]):
                raise ValueError("isolated-cavity inputs differ")
        mu = prediction[0]
        if not torch.allclose(mu[::2],mu[1::2],atol=2e-5,rtol=2e-5):
            raise ValueError("distinguishable predictions on identical paired inputs")
        y = panel.y*panel.factor[:,None]
        diff = (y[::2]-y[1::2]).repeat_interleave(2,0)
        extra["null_floor_mse"] = .25*_mse(b,diff)
    panel.emit("main", prediction, mask, "uniform", extra)
    if panel.task=="CY" and all("y8" in r for r in panel.rows):
        # Diagnostic persistence of current reconstruction to t+8, explicitly
        # not a separately trained forecast head. Never provided a future tap.
        target = torch.zeros_like(panel.y)
        for i,r in enumerate(panel.rows):
            v = torch.as_tensor(r["y8"], device=sy.device)
            c = v.size(-1)
            target[i,:len(v),:c] = (v-b["ymean"][i,:c])/b["ystd"][i,:c]
        panel.emit("persistence_tplus8_frames", prediction, mask, "uniform", target=target)


@lru_cache(maxsize=16)
def _profile(root, task, stamp):
    """Per-worker training summaries only. Never cache held-out outcomes."""
    train = Cases(root,task,"train")
    norm = scales(train)
    greedy = _greedy(train,norm) if task in SENSORS else None
    train.load.cache_clear()
    return norm, greedy


@lru_cache(maxsize=16)
def _heldout(root,task,stamp,context):
    train = Cases(root,task,"train")
    src = select_support(train,context)
    result = (support(src),scales(src))
    train.load.cache_clear()
    return result


def _score(model, row, task, root, writer, device, smoke):
    root = Path(root).resolve()
    provenance = root/task/"provenance.json"
    stamp = provenance.stat().st_mtime_ns if provenance.is_file() else None
    norm, greedy = _profile(root,task,stamp)
    test = Cases(root,task,"test")
    held = row["track"]=="heldout"
    # Test rows are scored immediately; the only retained rows are a fixed
    # subsample for secondary acquisition/partition views.
    sensor = task in SENSORS and row["track"]=="single"
    mechanism = row["model"]=="QPE" and row["track"]=="single"
    for context in ((0,16,64) if held else (0,)):
        if context:
            ctx, stats = _heldout(root,task,stamp,context)
        else:
            ctx = support([])
            stats = identity(norm,task) if held else norm
        calibration = None if held else _point_scale(
            model, Cases(root,task,"val"), stats, ctx, device, smoke)
        pool = {}
        def make(rows):
            return Panel(rows,task,context,stats,ctx,norm[1],calibration,device,writer)
        def ordinary():
            limit = min(2,len(test)) if smoke else len(test)
            for i in range(limit):
                r = test[i]
                if sensor or mechanism:
                    _collect(pool,r,task,1 if smoke else 32)
                if smoke:
                    r = _thin(r,64)
                elif "_mesh" in _layer(r):
                    r = _thin(r,1024)
                yield r
        # Keep isolated pairs together, even when strides change around a
        # high-resolution mesh case in the sorted file list.
        def runs():
            buf, prev = [], None
            for r in ordinary():
                null = _layer(r)=="null"
                if prev!=null or len(buf)==16:
                    yield from _batches(buf)
                    buf = []
                buf.append(r)
                prev = null
            yield from _batches(buf)
        for rows in runs():
            _main(make(rows),model)
        for layer in sorted(pool):
            subset = [r for key in sorted(pool[layer]) for r in pool[layer][key]]
            for rows in _batches(subset,max_cases=8):
                panel = make(rows)
                if sensor:
                    _acquire(panel,model,greedy,row["model"] in ("QPE","GlobalGaussian"))
                if mechanism:
                    _diagnostics(panel,model)


@torch.inference_mode()
def evaluate(model, row, root, csv_path, device, smoke=False):
    """Score one frozen fit, preserving an existing output on failure."""
    model.eval()
    device, csv_path = torch.device(device), Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=FIELDS)
            writer.writeheader()
            for task in domains(row,testing=True):
                _score(model,row,task,root,writer,device,smoke)
        tmp.replace(csv_path)
    finally:
        tmp.unlink(missing_ok=True)
    return csv_path
