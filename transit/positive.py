"""Positive controls with exact observability from 15 sites. Independent of H9."""
from pathlib import Path
import sys
import numpy as np
import torch
from evolve import panel
from subspace import physical
from latent import bank
from candidate.score import table
from . import model,relay,inverse

MODES=np.array([[1,0],[0,1],[1,1],[1,-1],[2,1]])*np.pi/10


def features(points):
    phi=points@MODES.T
    return np.concatenate([np.cos(phi),np.sin(phi)],1)


def recover(x,points):
    # Spatial frequencies are known ONLY to this privileged observability check.
    design=features(np.argwhere(panel.MASK))
    if np.linalg.matrix_rank(design)!=2*len(MODES):
        raise ValueError("sensing rank")
    coef=x@np.linalg.pinv(design).T
    re,im=np.split(coef,2,axis=-1)
    state=re+1j*im
    # Query-specific complex multiplier from all four transitions.
    factor=(state[:,1:]*state[:,:-1].conj()).sum(1)/(abs(state[:,:-1])**2).sum(1)
    future=state[:,-1:, :]*factor[:,None]**np.array([1,2])[None,:,None]
    return np.concatenate([future.real,future.imag],2)@features(points).T


def panel_data(case,n=96):
    rng=np.random.default_rng(192791)
    vel=rng.uniform(-1.25,1.25,(n,2))
    radius=np.linalg.norm(MODES,axis=1)
    if case=="wave":
        phase=rng.uniform(.3,1.75,(n,1))*rng.choice([-1,1],(n,len(MODES)))*radius
        decay=0.
    elif case=="advection":
        phase=vel@MODES.T
        decay=-rng.uniform(.02,.15,(n,1))*radius**2
    else:
        raise ValueError(case)
    a=rng.normal(size=phase.shape)+1j*rng.normal(size=phase.shape)
    h=a[:,None,:]*np.exp((decay+1j*phase)[:,None,:]*np.arange(7)[None,:,None])
    coeff=np.concatenate([h.real,h.imag],2)
    pts=np.indices((10,10)).reshape(2,-1).T+5
    x=coeff[:,:5]@features(np.argwhere(panel.MASK)).T
    y=coeff[:,5:]@features(pts).T
    oracle=recover(x,pts)
    np.testing.assert_allclose(oracle,y,rtol=1.e-9,atol=1.e-10)
    mu=x[:,-1:].mean(2,keepdims=True)
    sd=np.sqrt(((x-mu)**2).mean((1,2),keepdims=True))
    q=np.zeros((n,5,20,20),dtype=np.float32)
    q[:,:,panel.MASK]=(x-mu)/sd
    return q,mu,sd,y,oracle


def measure(pred,y):
    def motion(z):
        return (z[:,1]-z[:,0]).reshape(-1,10,10)[:,3:7,3:7]
    t=motion(y)
    v=motion(pred)
    return dict(energy_skill=1.-np.mean((v-t)**2)/np.mean(t**2),
                change_center=np.mean(np.sqrt(np.mean((v-t)**2,(1,2)))))


@torch.no_grad()
def run(base,out):
    torch.set_num_threads(1)
    rows=[]
    cases=[(k,*panel_data(k)) for k in ("wave","advection")]
    for case,q,mu,sd,y,r in cases:
        ref=physical.predict(q)["SpectralProbe"]*sd+mu
        for a,v in (("KnownBasis",r),("SpectralProbe",ref),("Trace",bank.predict(q)[0]*sd+mu)):
            rows.append(dict(case=case,arm=a,seed=-1,updated=False,**measure(v,y)))
    for name,engine,group in (("SpecFlow",model,"spectral"),("GridFlow",relay,"relay"),
                               ("InverseFlow",inverse,"source")):
        for s in range(8):
            for case,q,mu,sd,y,r in cases:
                fold="Acoustic" if case=="wave" else "RB"
                ck=base/group/f"{fold}.Flow.{s}.pt"
                import json
                meta=json.loads(ck.with_suffix(".json").read_bytes())
                if panel.sha(ck)!=meta["sha256"]:
                    raise ValueError(ck)
                f=engine.build("Flow",panel.MASK).eval()
                f.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True))
                v=f(torch.from_numpy(q)).numpy()*sd+mu
                for updated in (True,False):
                    if not updated and not meta["selected_step"]:
                        v=physical.predict(q)["SpectralProbe"]*sd+mu
                    rows.append(dict(case=case,arm=name,seed=s,updated=updated,**measure(v,y)))
        print(name,flush=True)
    table(out,rows)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
