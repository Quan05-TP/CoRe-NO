"""Curator-only analysis of the independent paired interventions.

Operations on target values begin only after the trial seal is verified.
No trained model or tuning routines in the scorer.
"""
import json,sys
from pathlib import Path
import numpy as np

from . import intervention as I,lock,tournament as T,factorial as F
from . import compare as B,select as D,bank,paired_risk as R
from ..h21 import exterior as E

NAMES=I.NAMES
# Sixteen measured response coordinates. A matched pair may be near a
# zero independently of the overall material or source effect.
EFFECTS=("total",*F.LABELS,"medium_flip","source_flip")
PARITY=("reflected","antisymmetric","symmetric_defect")

def responses(root,receipt):
    depot=root.parent/"pack"
    if E.digest(depot/"data.json")!=receipt["stock"]:raise ValueError("data drift")
    doc=json.loads((depot/"data.json").read_bytes())
    x=I.read(depot,doc)
    from . import resolvable
    archives=root.parent/"resolved"
    if resolvable.digest(archives/"changes.json")!=doc["resolution"]:
        raise ValueError("replay change log")
    raw,hashes=I.raw(archives)
    if hashes!=doc["intervention"]["archives"]or not np.array_equal(raw,x[:I.TOTAL]):
        raise ValueError("factorial archive changed")
    ys=[]
    for name,n in zip(NAMES,I.ROWS):
        values=[]
        for f in I.files(archives,name):
            with np.load(f,allow_pickle=False)as u:
                if not np.array_equal(u["x"][:,124:],u["d"][:,bank.CENTER]):
                    raise ValueError(f)
                values.append(u["d"][:,bank.CENTER])
        y=np.ascontiguousarray(np.vstack(values),dtype=float)
        if y.shape!=(n,16)or not np.isfinite(y).all():raise ValueError(name)
        ys.append(y)
    return x,ys

def factors(a):
    """All channels give one vector per quartet. Norms are over those vectors."""
    q=a.reshape(-1,4,16)
    m=q.reshape(-1,2,2,16)
    # Normalizing by 2 makes the energy of medium difference equal to
    # the sum of medium and interaction (ordinary units, no differences
    # divided by an ill-conditioned estimate of a parameter change).
    f=F.contrast(a)
    return (q.reshape(-1,64),*f.transpose(1,0,2),
            (m[:,:,1]-m[:,:,0]).reshape(-1,32)*.5,
            (m[:,1]-m[:,0]).reshape(-1,32)*.5)

def metrics(y,a,n):
    if y.shape!=a.shape or len(y)%n:raise ValueError("clusters")
    def cluster(t):return t.mean(1).reshape(n,-1).mean(1)
    return np.stack([cluster(y*y),cluster(a*a),cluster(a*y),cluster((a-y)**2)],axis=0)

def paired(y,p,negative,n):
    vals=[metrics(t,q,n)for t,q in zip(factors(y),factors(p))]
    if negative is not None:
        vals.extend((metrics(-y,negative,n),metrics(y,.5*(p-negative),n),
                     # The even component should be zero for the acoustic twins.
                     # Record its absolute error against zero, scaled later by
                     # the positive-orientation energy, without a cosine score.
                     metrics(np.zeros_like(y),.5*(p+negative),n)))
    return np.stack(vals)

def extract(root,m,roster):
    analytic={}
    timing=[]
    for key in B.M.ANALYTIC:
        path=root/"analytic"/(m+"_"+key+".npz")
        with np.load(path,allow_pickle=False)as d:
            for k in d.files:
                if k.startswith(I.PREFIX):analytic[k[len(I.PREFIX):]]=d[k].astype(float)
        timing.append(dict(layout=m,arm=key,seed=-1,seconds=json.loads(
            path.with_suffix(".json").read_bytes())["intervention"]))
    if set(analytic)!=set(B.M.CLOSED):raise ValueError("controls")
    for arm in roster:
        def load(seed):
            if arm in analytic:return analytic[arm]
            path=root/"trial"/(D.name(seed,m,arm)+".npz")
            timing.append(dict(layout=m,arm=arm,seed=seed,seconds=json.loads(
                path.with_suffix(".json").read_bytes())["intervention"]))
            with np.load(path,allow_pickle=False)as a:return a["counter"].astype(float)
        yield arm,[load(seed)for seed in B.SEEDS],timing

def summarize(values,keys,roster,mode,name):
    # values [method,replicate,contrast,moment,cluster].
    a=values.mean((1,4))
    if not np.isfinite(a).all():raise ValueError("nonfinite")
    shares=a[0,:,0]
    if np.min(shares[:len(EFFECTS)])<=0:raise ValueError("no effect")
    out=[]
    for i,arm in enumerate(roster):
        for j,key in enumerate(keys):
            v,w,z,e=a[i,j]
            defect=key=="symmetric_defect"
            if defect:v=shares[0]
            cos=z/np.sqrt(v*w) if w>0 and not defect else None
            out.append(dict(layout=mode,bank=name,arm=arm,contrast=key,
                clusters=values.shape[-1],energy=v,pred_energy=w,cosine=cos,
                scale=np.sqrt(w/v),error=e,relative_mse=e/v,
                reduction=100.*(1.-e/v) if not defect else None,
                share=v/sum(shares[1:5]) if key in F.LABELS else None))
    return out

def uncertainty(values,keys,roster,mode,name,draws=2000):
    # Secondary, descriptive only. Keep the strongest rival in each draw.
    rng=np.random.default_rng(452362)
    m,s,k,_,n=values.shape
    ws=R.weights(rng,draws,s)
    wq=R.weights(rng,draws,n)
    out=[]
    for j,key in enumerate(keys):
        if key=="symmetric_defect":continue
        a=values[:,:,j,3]
        v=values[0,0,j,0]
        risk=a.mean((1,2))
        best=1+np.argmin(risk[1:])
        # In units of zero forecast error each time, including when a
        # perfect competitor makes a ratio to the strongest singular.
        bs=R.resample(a,ws,wq)
        baseline=wq@v
        benefit=100.*(1.-bs[:,0]/baseline)
        dl=100.*(bs[:,1:].min(1)-bs[:,0])/baseline
        l,h=R.bands(dl)
        wl,wh=R.bands(benefit)
        out.append(dict(layout=mode,bank=name,arm=roster[0],contrast=key,
            rival=roster[best],reduction=100.*(1.-risk[0]/v.mean()),low=wl,high=wh,
            advantage=100.*(risk[best]-risk[0])/v.mean(),gap_low=l,gap_high=h,
            seeds_won=int((a[0].mean(-1)<a[1:].mean(-1).min(0)).sum())))
    return out

def evaluate(root,out,ys,roster,draws):
    rows=[]
    comp=[]
    times=[]
    for mode in B.MODES:
        buf={k:[] for k in NAMES}
        for arm,preds,timing in extract(root,mode,roster):
            offset=0
            for j,(y,n,name)in enumerate(zip(ys,I.CLUSTERS,NAMES)):
                pos=slice(offset,offset+len(y))
                neg=slice(offset+I.TOTAL,offset+I.TOTAL+len(y))
                p=np.stack([paired(y,p[pos],p[neg] if j<2 else None,n) for p in preds])
                buf[name].append(p)
                offset+=len(y)
        times+=timing
        for j,name in enumerate(NAMES):
            keys=EFFECTS+(PARITY if j<2 else ())
            values=np.stack(buf[name])
            rows.extend(summarize(values,keys,roster,mode,name))
            comp.extend(uncertainty(values,keys,roster,mode,name,draws))
    T.table(out/"intervention.csv",rows)
    T.table(out/"sensitivity.csv",comp)
    T.table(out/"probe_runtime.csv",times)

def score(root,pin,out,sim=None,draws=2000):
    receipt=lock.verify(root,pin)
    _,ys=responses(root,receipt)
    evaluate(root,out,ys,T.roster(receipt["primary"]),draws)

if __name__=="__main__":
    score(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
