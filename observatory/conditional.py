"""Controlled test of observability under a shared spatial basis.

Run from the repository root
    python -B -m observatory.conditional ../work/h10_data

Input files contain only the three frozen layout dictionaries. No H10 test
fields, model predictions, held-out IDs or GPU programs are used. The
source and target are synthetic. Wave and advection-diffusion dynamics
vary across target trajectories. The spatial basis is shared in the
positive control and moves in the negative control. An additional
two-hypothesis experiment checks the exact H9 plane-wave ambiguity.

The source gives 128 noiseless pairs of exterior snapshots and concurrent
center observations under fixed source evolution, plus its center change
for the linear control. DMD learns the observed spatial mode dictionary
and center readout. Only when the spatial operator is injective on the
active modes and the source eigenvalues are distinct can the source
eigenvectors identify that dictionary up to scaling and permutation.
Five target exterior observations then identify a scalar pole for each
excited mode provided that the target keeps those eigenvectors and uses
fixed poles over seven frames. No such guarantee is made under noise,
changing spatial modes, hidden forcing or a nonstationary generator.

Each layout sees 15 stations for 5 times. Four common blocks of 96 paths
are generated per mechanism. Target noise uses one Gaussian field per
time and trajectory, evaluated at the selected stations. Its standard
deviation is a fraction of the path's root half-sum of squared modal
amplitudes at t=0. This signal reference is invariant across layouts.
The estimator never receives the amplitudes, true frequencies or noise.
In the shifted case, the spatial frequencies and dispersion both change.

The known two-state minimax calculation assumes the hypotheses themselves
are given and the observations are noiseless. It is a bound for that
particular pair. The modal predictor is a separate analytic estimator.
Neither calculation measures the trained H10 network's performance.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_name] = "1"

import numpy as np
from evolve.panel import MASK
from transit.alias import spatial, twins
from .design import DOMAINS, KEYS, _check

CENTER = np.indices((4,4)).reshape(2,-1).T + 8
MODES = np.array([[1,0],[0,1],[1,1],[1,-1],[2,1]], dtype="f8")*np.pi/10
OFFSET = np.array([[0,1],[-1,0],[1,0],[0,-1],[1,-1]], dtype="f8")*.5*np.pi/10
SEEDS = (511891, 511892, 511893, 511894)
CONDITIONS = ((False,0.),(False,.01),(False,.05),(True,0.),(True,.05))
FAMILIES = ("wave", "advection")
MODELS = ("Modal", "StableModal", "SourceLinear", "Hold")


def signals(kind, seed, shifted=False):
    """Generate latent coefficients. These remain on the simulation side."""
    rng = np.random.default_rng(seed)
    n = 128 if kind == "source" else 96
    k = MODES + shifted*OFFSET
    mag = np.linalg.norm(k, axis=1)
    amp = rng.normal(size=(n, len(k))) + 1j*rng.normal(size=(n, len(k)))
    if kind == "source":
        pole = 1j*np.linspace(.31, 2.7, len(k))[None,:] - .025
    elif kind == "wave":
        pole = 1j*rng.uniform(.3,1.75,(n,1))*rng.choice([-1,1], (n,len(k)))*mag
    elif kind == "advection":
        pole = 1j*(rng.uniform(-1.25,1.25,(n,2)) @ k.T) - rng.uniform(.02,.15,(n,1))*mag**2
    else:
        raise ValueError("unknown family")
    series = amp[:,None,:]*np.exp(pole[:,None,:]*np.arange(7)[None,:,None])
    noise_unit = np.sqrt(.5*(abs(amp)**2).sum(1))[:,None,None]
    field = np.random.default_rng(seed+10000).normal(size=(n,5,20,20))
    return k, series, field*noise_unit[...,None]


def observe(data, sites, noise):
    """Return readings and scoring targets separately."""
    k, series, field = data
    history = (series[:,:5] @ np.exp(-1j*sites@k.T).T).real
    observed = history + noise*field[:,:,sites[:,0],sites[:,1]]
    center = (series @ np.exp(-1j*CENTER@k.T).T).real
    return observed, center


def fit(x, y):
    """Learn from paired source data. The simulation modes are not passed."""
    u,s,_ = np.linalg.svd(x[:,0].T, full_matrices=False)
    basis = u[:,s > 1e-10*s[0]]
    transfer = basis.T @ x[:,1].T @ np.linalg.pinv(basis.T @ x[:,0].T)
    _,vectors = np.linalg.eig(transfer)
    external = basis @ vectors
    extension = np.linalg.pinv(x[:,0]) @ y[:,0]
    projection = basis @ basis.T
    readout = extension.T @ external
    linear = np.linalg.pinv(x.reshape(len(x),-1), rcond=1e-10) @ (y[:,6] - y[:,5])
    return dict(encoder=np.linalg.pinv(external), readout=readout, linear=linear,
                span=projection, extension_norm=float(np.linalg.norm(extension, 2)))


def forecast(est, x):
    """The only target values available at inference are 15 by 5 readings."""
    if x.ndim != 3 or x.shape[1:] != (5,15):
        raise ValueError("expected 5 frames and 15 stations")
    latent = x @ est["encoder"].T
    prev = latent[:,:-1]
    pole = (prev.conj()*latent[:,1:]).sum(1)/np.maximum((abs(prev)**2).sum(1), 1e-24)

    def decode(p):
        return ((latent[:,-1]*(p*p-p)) @ est["readout"].T).real
    return dict(Modal=decode(pole), StableModal=decode(pole/np.maximum(1.,abs(pole))),
                SourceLinear=x.reshape(len(x),-1) @ est["linear"],
                Hold=np.zeros((len(x),16)))


def pair_bound(sites, family="wave"):
    """Exact two-state noiseless minimax RMSE using a known hypothesis set."""
    x = twins(sites,range(5),family)
    d = np.diff(twins(CENTER,[5,6],family),axis=1)[:,0]
    gap = float(np.max(abs(x[0]-x[1])))
    indistinguishable = gap < 1e-12
    # A common midpoint attains the triangle-inequality lower bound.
    # Distinct noiseless observations identify the corresponding candidate.
    half = float(np.sqrt(np.mean((d[0]-d[1])**2))/2)
    if indistinguishable:
        selection = np.broadcast_to(d.mean(0),d.shape)
    else:
        nearest = ((x[:,None]-x[None])**2).sum((2,3)).argmin(1)
        selection = d[nearest]
    achieved = float(np.sqrt(((selection-d)**2).mean(1)).max())
    lower = half if indistinguishable else 0.
    np.testing.assert_allclose(achieved,lower,rtol=0.,atol=1e-12)
    return dict(case=family, rank=int(np.linalg.matrix_rank(spatial(sites),tol=1e-10)),
                max_abs_observation_gap=gap, indistinguishable=indistinguishable,
                half_target_distance=half, minimax_rmse=lower, achieved_rmse=achieved)


def load_layouts(folder):
    layouts, pins = {}, {}
    for fold in DOMAINS:
        raw = (folder/(fold+".json")).read_bytes()
        bundle = json.loads(raw)
        if set(bundle) != set(KEYS):
            raise ValueError("incomplete layout dictionary")
        pins[fold] = sha256(raw).hexdigest()
        for key in KEYS:
            sites = _check(bundle[key])
            if key == "H9":
                np.testing.assert_array_equal(sites, np.argwhere(MASK))
            layouts[fold,key] = sites
    return layouts,pins


def evaluate(layouts):
    source = signals("source",22398)
    estimators, pairs, contrasts = {}, [], []
    for key,sites in layouts.items():
        est = fit(*observe(source, sites, 0.))
        if len(est["encoder"]) != 10:
            raise ValueError("source sensing rank too low")
        estimators[key] = est
        for case in ("wave", "advection", "diffusion"):
            pairs.append(dict(fold=key[0], layout=key[1], **pair_bound(sites,case)))

    rows = []
    # Duplicated folds share identical synthetic trajectories. Do not pool folds.
    for case in FAMILIES:
        for shift,noise in CONDITIONS:
            seeds = [signals(case, s, shift) for s in SEEDS]
            errors, details = {}, {}
            for key,sites in layouts.items():
                est = estimators[key]
                raw = [observe(d,sites,noise) for d in seeds]
                x = np.concatenate([u for u,v in raw])
                truth = np.concatenate([v[:,6]-v[:,5] for u,v in raw])
                preds = forecast(est,x)
                if not shift and noise == 0.:
                    np.testing.assert_allclose(preds["Modal"],truth,rtol=0.,atol=1e-9)
                residual = np.linalg.norm(x-x@est["span"])/np.linalg.norm(x)
                details[key] = dict(off_span_rms_ratio=float(residual),
                                    extension_norm=est["extension_norm"])
                errors[key] = {m:np.sqrt(((preds[m]-truth)**2).mean(1)) for m in MODELS}
            # Pointwise, conditional on the fixed source, modes and sensor designs.
            weights = np.random.default_rng(8129).multinomial(
                len(truth), np.full(len(truth), 1/len(truth)), size=2000)
            contrasts.extend(compare_target(errors, weights, case, shift, noise))
            for (fold,name),by_model in errors.items():
                for m,e in by_model.items():
                    baseline = errors[fold,"H9"][m]
                    z = by_model["Hold"]
                    healthy = baseline.mean() > 1e-10
                    gain = 100*(1-e.mean()/baseline.mean()) if healthy else None
                    if healthy:
                        ci = np.quantile(100*(1-(weights@e)/(weights@baseline)),[.025,.975])
                    else:
                        ci = [None,None]
                    rows.append(dict(fold=fold,layout=name,case=case,shift=shift,noise=noise,
                                     model=m,n=len(truth),rmse=float(e.mean()),
                                     pooled_skill_pct=float(100*(1-(e@e)/(z@z))),
                                     gain_vs_h9_pct=gain,lo95=ci[0],hi95=ci[1],
                                     **details[fold,name]))
    return rows,pairs,contrasts


def compare_target(errors, weights, case, shift, noise):
    """Post-hoc sensitivity. Reselect control in each paired resample."""
    for fold in DOMAINS:
        predictions = errors[fold,"Target"]
        for model in ("Modal","StableModal"):
            observed = predictions[model]
            comparisons = {
                "OtherLayouts": {k:errors[fold,k][model] for k in KEYS if k != "Target"},
                "OtherLayoutsPlusHold": {**{k:errors[fold,k][model] for k in KEYS if k != "Target"},
                                         "Hold":predictions["Hold"]},
                "Hold": {"Hold":predictions["Hold"]},
            }
            for label,controls in comparisons.items():
                winner = min(controls, key=lambda key:controls[key].mean())
                ref = controls[winner]
                # Numerical zero references yield meaningless percentage gains.
                valid = ref.mean() > 1e-10
                gain,lo,hi = None,None,None
                if valid:
                    gain = 100*(1-observed.mean()/ref.mean())
                    denominator = np.min([weights@e for e in controls.values()],axis=0)
                    lo,hi = np.quantile(100*(1-(weights@observed)/denominator),[.025,.975])
                yield dict(fold=fold,case=case,shift=shift,noise=noise,model=model,
                           comparison=label,winner=winner,target_rmse=float(observed.mean()),
                           control_rmse=float(ref.mean()),gain_pct=gain,lo95=lo,hi95=hi)


def _csv(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def run(root):
    layouts,pins = load_layouts(root/"layouts")
    rows,pairs,contrasts = evaluate(layouts)
    out = root/"synthetic"
    out.mkdir(parents=True,exist_ok=True)
    tables = {"modal.csv":_csv(rows), "twins.csv":_csv(pairs)}
    audit = dict(layout_sha256=pins, source_seed=22398, target_seeds=SEEDS,
                 source_count=128, observations=[5,15], target_center=[4,4],
                 score_rows=len(rows), pairs=len(pairs), draws=2000,
                 noise="one Gaussian field scaled to latent RMS, common across layouts",
                 interpretation="matched synthetic paths, pointwise intervals, folds reuse paths",
                 sha256={k:sha256(v).hexdigest() for k,v in tables.items()})
    tables["audit.json"] = (json.dumps(audit,sort_keys=True,indent=2)+"\n").encode()
    # Keep post-hoc analyses separate from the original score-file audit.
    tables["sensitivity.csv"] = _csv(contrasts)
    sensitivity = dict(purpose="post-hoc, reselect controls within each draw",
                       draws=2000, unit="paired trajectory", simultaneous=False,
                       rows=len(contrasts), scores_sha256=audit["sha256"]["modal.csv"],
                       sha256=sha256(tables["sensitivity.csv"]).hexdigest())
    tables["sensitivity.json"] = (json.dumps(sensitivity,sort_keys=True,indent=2)+"\n").encode()
    for name,bits in tables.items():
        path = out/name
        if path.exists() and path.read_bytes() != bits:
            raise ValueError("refusing to overwrite " + str(path))
        if not path.exists():
            path.write_bytes(bits)
    print("Synthetic layout controls", len(rows), "scores and", len(pairs), "two-state bounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
