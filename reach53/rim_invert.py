"""A linear superposition diagnostic on every surrounding layout.

The posterior here is for a stated prior. It is not a calibrated uncertainty
estimate on unmodeled systems. No panel or physical-scale ID enters inference.
"""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.special import j0
from scipy.special import softmax
from .rim_plan import GAPS,LAYOUTS,K,STRIDES,CORE,frames_at,slots,rings
from .archive import get,load
from .span_score import rows
from .metrics import decompose,align
from .frames import dct

PANELS=("Inclusion","Interface","Rolls","Buoyant")
MANIFOLD=("Spectral","Transport","Static","Adaptive","Short","Clean")
WAVES=(.08,.15,.24,.4,.68,1.2,1.95)
LENGTHS=(1.2,2.7,5.,9.,16.,35.,65.)
VOLUME=(.07,.21,.51,1.05,1.84,2.68)


def null_mean(n):
    u=np.eye(n)
    return u-u.mean(0)


def dipole(b,dims):
    # Compute the odd part by pairing exactly opposite coordinates.
    h=b.reshape(*b.shape[:-1],dims,dims)
    return (.5*(h-np.flip(h,(-2,-1)))).reshape(b.shape)


def data(scenarios,array):
    """One view, with times in measured step units. No spatial pitch ID."""
    assert array.shape[1:]==(5,225)
    batch=[]
    for g,z,s in scenarios:
        chosen=slots()[GAPS.index(g),z]
        batch.append(array[:,frames_at(s)][:,:,chosen].reshape(-1,75))
    return np.stack(batch)


def spectrum(pos,history):
    """Space-time correlation of superimposed plane waves, drift and passive background."""
    dx=np.linalg.norm(pos[:,None]-pos[None,:],axis=-1)
    t=np.abs(history[:,None]-history[None])
    w=np.array([.76,1.,1.24])[:,None,None]
    wi=np.array([.24,.52,.24])[:,None,None]
    for k in WAVES:
        spatial=j0(w*k*dx)
        for f in VOLUME:
            yield 0,k,f,(spatial*np.cos(w*f*t)*wi).sum(0)
    for l in LENGTHS:
        for v in (.04,.13,.37,.8,1.5):
            a=1.+(v*t)**2
            cov=np.exp(-.5*(dx/l)**2/a-.03*(v*t)**2)/a
            yield 1,1./l,v,cov
    for l in LENGTHS:
        for v in (.13,.54):
            a=1.+(v*t)**2
            q=np.exp(-.5*(dx/l)**2/a-.03*(v*t)**2)/a
            yield 2,1./l,v,.10*q+.90*np.exp(-.5*(dx/30.)**2)


def points(g,z,s):
    t=np.repeat([-2*s,-s,0],25)
    p=tuple(rings(g)[z])
    sites=np.asarray(3*p+2*tuple(CORE),float)+.5
    return sites,np.r_[t,np.repeat([-1,0],16)]


def condition(K,n,eps=.0025):
    """Conditional increment under a spatially and temporally uniform unknown bias."""
    g=K[:,:n,:n]+eps*np.eye(n)
    a=K[:,n:,:n].reshape(len(g),2,16,n)
    b=np.diff(a,axis=1)[:,0]
    q=np.linalg.inv(g)
    proj=q.sum(1,keepdims=True)
    bias=proj.sum(-1,keepdims=True)
    q-=proj.swapaxes(1,2)@proj/bias
    h=b@q
    s,ld=np.linalg.slogdet(g)
    assert np.all(s>0.)and np.all(bias>0.)
    ld+=np.log(bias[:,0,0]/n)
    v=K[:,n:,n:]
    v=v[:,:16,:16]+v[:,16:,16:]-v[:,16:,:16]-v[:,:16,16:]
    return q,ld,h,v-h@b.swapaxes(1,2),v


@lru_cache(maxsize=1)
def compile(g,z,s):
    items=list(spectrum(*points(g,z,s)))
    tag=np.array([k for k,r,f,c in items])
    allk=np.stack([c for k,r,f,c in items])
    q,ld,h,post,v=condition(allk,75)
    return tag,q,ld,h,post,v


def predict(x,calc):
    tag,q,ld,h,post,v=calc
    a=x.astype("d")-x.mean(-1,keepdims=True,dtype='d')
    # Integrate an unknown amplitude with a scale-invariant reference measure.
    norm=np.sqrt(np.mean(a*a,axis=1,keepdims=True)).clip(min=1.e-15)
    b=a/norm
    energy=np.einsum('ni,lij,nj->nl',b,q,b,optimize=True)/(x.shape[1]-1)
    ell=-.5*(ld[None]/74.+np.log(energy.clip(min=1.e-8)))
    r=(a@h.reshape(-1,75).T).reshape(len(x),len(tag),16)
    keep=np.all(np.isfinite(r))
    if not keep:raise ArithmeticError("non-finite predictor")
    def mix(q,sel):
        choose=softmax(q*ell[:,sel],1)
        return (r[:,sel]*choose[...,None]).sum(1)
    groups={name:mix(16,tag==j)for j,name in enumerate(MANIFOLD[:3])}
    for name,size in zip(MANIFOLD[3:],(16,4,74)):
        groups[name]=mix(size,np.ones(len(tag),bool))
    return groups


def projection():
    # DCT is ordered by squared frequency, DC, the two first slopes,
    # the other 13 terms. Opposite points give opposite first slopes.
    u=np.linalg.qr(dct().astype("d"))[0]
    return np.stack((u[:,1:3]@u[:,1:3].T,u[:,3:]@u[:,3:].T,
                     u[:,0:1]@u[:,0:1].T))


def bayes(calc):
    tag,q,ld,h,post,v=calc
    proj=projection()
    num=np.einsum("lij,bij->lb",post,proj)
    den=np.einsum("lij,bij->lb",v,proj)
    assert np.all(num>=-1.e-7)and np.all(den>=num-1.e-7)
    ratio=1.-num/den.clip(min=1.e-12)
    assert np.all(np.isfinite(ratio))
    table=[]
    for j,name in enumerate(MANIFOLD[:3]):
        a,b,c=ratio[tag==j].mean(0)
        table.append(dict(prior=name,first=a,rest=b,level=c))
    return table


def score(y,z):
    a=align(decompose(y,z).sum(0))
    return dict(spatial=a["risk"][3],full=a["risk"][4],first=a["risk"][1],
                rest=a["risk"][2],cosine=a["cosine"][1],amplitude=a["amplitude"][1],
                spatial_sse=a["reduction"][3],max_gain_sse=a["corrected"][3])


def run(folder,out):
    cases=[]
    priors=[]
    items={}
    for p in PANELS:
        f=get(folder/(p+".json"))
        items[p]=load(folder/(p+".npz"),f["data"])
    allx=np.concatenate([v["x"] for v in items.values()])
    steps=[len(v["x"]) for v in items.values()]
    for g in GAPS:
        for z in range(K):
            for s in STRIDES:
                setup=dict(gap=g,layout=LAYOUTS[z],stride=s)
                x=data([(g,z,s)],allx)[0]
                calc=compile(g,z,s)
                for v in bayes(calc):priors.append(dict(**setup,**v))
                pred=predict(x,calc)
                for name,A in pred.items():
                    for (p,w),b in zip(items.items(),np.split(A,np.cumsum(steps)[:-1])):
                        for r in [0]+list(np.unique(w["scale"])):
                            mask=(w["scale"]==r)|(r==0)
                            row=score(w["y"][mask].astype("d"),b[mask])
                            cases.append(dict(panel=p,model=name,scale=r,windows=int(mask.sum()),
                                              **setup,**row))
        print("gap",g,flush=True)
    out.mkdir(exist_ok=True,parents=True)
    rows(out/"prior.csv",priors)
    rows(out/"linear.csv",cases)


if __name__=="__main__":run(Path(sys.argv[1]),Path(sys.argv[2]))
