"""Compare fixed and posterior-variance choices given 27 identical readings."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax
from .aperture import contract,design,GAPS,CORE,NAMES,N,COMMON,available,start
from .rim_invert import PANELS,spectrum,condition,predict,score,MANIFOLD
from .metrics import loss
from .span_score import rows
from .archive import get,load


def law(sites):
    target=np.asarray([(i,j,t)for t in (-1,0)for i,j in CORE])
    pts=np.concatenate((sites,target))
    items=list(spectrum(pts[:,:2]+.5,pts[:,2]))
    tag=np.array([q[0]for q in items])
    cov=np.stack([q[-1]for q in items])
    return (tag,*condition(cov,len(sites)))


def objective(post):
    # Trace on the centered subspace. No hidden target or surface
    # observation outside the common 27 enters these calculations.
    Q=np.eye(16)-1./16.
    return np.einsum('kij,ji->k',post,Q)


def posterior(x,prior):
    assert x.ndim==2 and x.shape[1]==COMMON and np.isfinite(x).all()
    tag,q,ld,_,_,_=prior
    v=x.astype("d")-x.mean(1,keepdims=True,dtype="d")
    norm=np.sqrt((v*v).mean(-1,keepdims=True)).clip(min=1.e-15)
    v=v/norm
    energy=np.einsum("bi,kij,bj->bk",v,q,v,optimize=True)/(COMMON-1.)
    return -.5*(ld[None]/(COMMON-1.)+np.log(energy.clip(min=1.e-10))),energy


def decide(pilot,prior,models):
    ell,energy=posterior(pilot,prior)
    residual=np.stack([objective(k[-2])for k in models],1)
    base=objective(prior[-2])[:,None]
    assert np.all(residual>0.)and np.all(residual<=base+1.e-7)
    # Common reference scale integrated out, per kernel. Temperature and
    # relative-value variants test sensitivity to conditional ambiguity.
    risk=residual/base.clip(min=1.e-10)
    choices={}
    tag=prior[0]
    for name,k in zip(MANIFOLD[:3]+("All","Low","High"),(16,16,16,16,4,26)):
        keep=tag==MANIFOLD.index(name) if name in MANIFOLD[:3]else np.ones(len(tag),bool)
        weights=softmax(k*ell[:,keep],1)
        for suffix,z in (("Fraction",weights@risk[keep]),
                         ("Energy",(weights*energy[:,keep])@residual[keep])):
            choices[name+suffix]=np.argmin(z,axis=1)
    return choices


def stats(y,out,z):
    # out is (window, action, position)
    per=loss(out-y[:,None])
    norm=loss(y).sum(0)
    d=np.arange(len(y))
    hits=per[d,z].sum(0)/norm
    shuffle=per.mean(0).T@np.bincount(z,minlength=N)/norm
    return dict(spatial=hits[0],full=hits[1],permuted=shuffle[0],
                **dict(zip(NAMES,np.bincount(z,minlength=N)/len(d))))


def run(folder,out):
    tables=[]
    fixed=[]
    prior=[]
    panels={p:load(folder/(p+".npz"),get(folder/(p+".json"))['data'])for p in PANELS}
    allx=available(np.concatenate([p["x"]for p in panels.values()]))
    splits=np.cumsum([len(p["y"])for p in panels.values()])[:-1]
    for j,g in enumerate(GAPS):
        schemas=design(g)
        laws=list(map(law,schemas))
        first=law(schemas[0,:COMMON])
        actions=decide(start(allx,g),first,laws)
        raw=contract()["index"][j]
        pred=[predict(allx[:,idx],model)for idx,model in zip(raw,laws)]
        for a,k in zip(NAMES,laws):
            for i,name in enumerate(MANIFOLD[:3]):
                sel=k[0]==i
                prior.append(dict(gap=g,action=a,prior=name,
                    remaining=float((objective(k[-2])[sel]/objective(first[-2])[sel]).mean()),
                    unconditional=float((objective(k[-2])[sel]/objective(k[-1])[sel]).mean())))
        for name in MANIFOLD:
            targets=np.stack([v[name]for v in pred],axis=1)
            for i,(p,w)in enumerate(panels.items()):
                y=w["y"].astype("d")
                x=np.split(targets,splits)[i]
                meta=dict(panel=p,reader=name,gap=g,windows=len(y))
                for pos,act in enumerate(NAMES):
                    fixed.append(dict(**meta,action=act,**score(y,x[:,pos])))
                for label,z in actions.items():
                    tables.append(dict(**meta,decision=label,**stats(y,x,np.split(z,splits)[i])))
                oracle=loss(x-y[:,None])[:,:,0].argmin(1)
                tables.append(dict(**meta,decision="Hindsight",**stats(y,x,oracle)))
        print("gap",g,flush=True)
    out.mkdir(exist_ok=True,parents=True)
    rows(out/"fixed.csv",fixed)
    rows(out/"decisions.csv",tables)
    rows(out/"variance.csv",prior)


if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
