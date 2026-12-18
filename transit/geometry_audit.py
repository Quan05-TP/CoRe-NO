"""Retrospective H8 validation-only sensor geometry diagnostic.

python -B -m transit.geometry_audit ../work/pathway_raw

Uses x and group only. The target is an exterior projection in the observed
time window. The 284 held-out sites exclude every site used by either mask.
This cannot establish future interior observability. Do not use to fit H9.
"""
import json
from pathlib import Path
import sys

import numpy as np
from chronos.report import _blocks
from evolve import panel

PINS={
    "Acoustic":"8a16170c993396df3e3d62b5b0b3a25ed532bae577f2241be74b9b11a548ad27",
    "RB":"5ed54efdbf0424e5d8e1d63161aa92df7d10c8b74d5359006f019612144070fa",
    "CFD":"5768c7835e9ee4cc477e1d058d02f58407be06e393e1d08c18feb6c26dc806a5"}


def geometry():
    original=panel.MASK.copy()
    common=original.copy()
    common[4,4]=False
    moved=common.copy()
    moved[4,5]=True
    exterior=np.ones((20,20),dtype=bool)
    exterior[5:15,5:15]=False
    test=exterior & ~(original | moved)
    x,y=np.indices((20,20))
    angle=np.pi*(x+y-8)/3.
    sine=np.sin(angle)
    sine[(x+y-8)%3==0]=0.
    cos=np.cos(angle)
    if (test.sum()!=284 or original.sum()!=15 or moved.sum()!=15 or
            np.any(sine[original]) or not np.isclose((sine[moved]**2).sum(),.75)):
        raise ValueError("unexpected geometry")
    # Partial out the constant offset and the other phase on the common holdout.
    h=np.column_stack((np.ones(test.sum()),cos[test]))
    s=sine[test]-h@np.linalg.lstsq(h,sine[test],rcond=None)[0]
    # For a pure pair with a common background, the difference is 2*sine.
    # Recovering the two unknown phases needs rank two on the sampled sites.
    pair=np.stack((cos,sine),axis=-1)
    if np.linalg.matrix_rank(pair[original])!=1 or np.linalg.matrix_rank(pair[moved])!=2:
        raise ValueError("alias witness failed")
    np.testing.assert_allclose((pair[test].T@s)/(s@s),[0.,1.],atol=1.e-12)
    return dict(original=original,moved=moved,common14=common),test,s


def oof(features,y,blocks):
    # Fit a single scalar projection per increment, with all four increments
    # from the same trajectory or physical condition kept together.
    pred=np.empty_like(y)
    k=features.shape[-1]
    for block in np.unique(blocks):
        hold=blocks==block
        a=features[~hold].reshape(-1,k)
        b=y[~hold].ravel()
        u=a.mean(0)
        v=b.mean()
        a=a-u
        gram=a.T@a
        penalty=.1*np.trace(gram)/k
        w=np.linalg.solve(gram+max(penalty,1.e-16)*np.eye(k),a.T@(b-v))
        pred[hold]=(features[hold]-u)@w+v
    return ((pred-y)**2).mean(1)


def analyze(root,task):
    masks,hold,s=geometry()
    file=root/(task+".val.npz")
    if panel.sha(file)!=PINS[task]:
        raise ValueError("expected pinned development archive")
    with np.load(file,allow_pickle=False) as data:
        x=data["x"].astype(float)
        ids=data["group"].tolist()
    if (x.shape!=(48,5,20,20) or np.any(x[:,:,5:15,5:15]) or
            not np.isfinite(x).all() or len(set(ids))!=48):
        raise ValueError("invalid H8 exterior")
    blocks=_blocks(task,ids)
    dx=np.diff(x,axis=1)
    z=dx[:,:,hold]
    coeff=(z@s)/(s@s)
    total=np.sum((z-z.mean(2,keepdims=True))**2)
    fraction=np.sum(coeff**2)*(s@s)/total
    err={name:oof(dx[:,:,mask],coeff,blocks) for name,mask in masks.items()}
    # Descriptive paired intervals conditional on the existing out-of-fold
    # predictions. The bootstrap does not retrain the ridge for each draw.
    n=len(np.unique(blocks))
    rng=np.random.default_rng(1037)
    counts=rng.multinomial(n,np.full(n,1./n),size=10000)[:,blocks]
    def gain(ref):
        return 100.*(1.-np.sqrt(err["moved"].mean()/err[ref].mean()))
    draws=100.*(1.-np.sqrt((counts@err["moved"])/(counts@err["original"])))
    return dict(task=task,sha256=panel.sha(file),n=len(ids),blocks=n,
                sine_exterior_change_energy_pct=100.*fraction,
                skill_vs_zero_pct={k:100*(1.-v.mean()/np.mean(coeff**2)) for k,v in err.items()},
                swap_rmse_gain_pct=gain("original"),added_site_vs_common14_pct=gain("common14"),
                swap_rmse_gain_ci95=np.quantile(draws,[.025,.975]).tolist(),
                wins=int(np.sum(err["moved"]<err["original"])))


if __name__=="__main__":
    print(json.dumps([analyze(Path(sys.argv[1]),t) for t in ("Acoustic","RB","CFD")],
                     ensure_ascii=False,indent=2))
