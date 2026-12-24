"""Development of a scalar transport law from exterior measurements.

All kernels are defined on point samples in [cell, cell, frame].
Within each tested law keep the signed cross-covariance between
observed samples, the destination increments and validation channels.
"""
from pathlib import Path
import json,sys,time
import numpy as np
from scipy.special import j0
from scipy.linalg import cho_factor,cho_solve
from continuum25 import intake as I

GRID=np.indices((4,4,10)).reshape(3,-1).T[:,[1,2,0]]+np.array([8,5,-1])
DEST=GRID[I.CORE]
assert np.all(DEST[:,2]==2)
BLOCKS=("travel","standing","roll","decay")


def spatial(pairs):
    i,j,t=pairs.T
    return np.hypot(i,j),t


def candidates(pairs):
    i,j,t=pairs.T
    r=np.arange(.05,4.9,.1)
    plane=j0(np.hypot(i,j)[:,None]*r)
    for speed in (.08,.15,.23,.35,.5,.68,.88,1.2,1.55,2.,2.6,3.45,4.6,6.1):
        w=speed*t[:,None]*r
        for omit in (0.,.26):
            k=plane*np.cos(w)*np.exp(-.5*(w*omit)**2)
            for smooth in (.33,.9,1.72,3.0):
                power=r*np.exp(-.5*(smooth*r)**2)
                decay=power/power.sum()
                yield ("travel",speed,omit,smooth), k@decay
    a,b=np.mgrid[-7:8,-7:8].reshape(2,-1)
    modes=(a>0)|((a==0)&(b>0))
    a,b=a[modes],b[modes]
    rho=np.hypot(a,b)
    basis=np.cos((np.pi/10)*(i[:,None]*a+j[:,None]*b))
    for speed in (.16,.4,.7,1.,1.4,1.7,2.,2.3,2.7,3.5,5.,7.):
        wave=np.cos(np.pi*speed*t[:,None]*rho/10.)
        v=wave*basis
        for exponent in (1.,2.,3.5,5.,7.):
            d=rho**(-exponent)
            yield ("standing",speed,exponent),v@(d/d.sum())
    for axis,(x,y) in enumerate(((i,j),(j,i))):
        for speed in (0.,.3,-.3,.9,-.9,2.,-2.):
            for broad,depth,step in ((.45,1.2,.43),(.9,2.,.3),(1.7,3.5,.21),(2.5,5.,.10),(4.,7.,.05)):
                y0=y-speed*t
                for period in (0.,.25):
                    space=np.exp(-.5*((x/broad)**2+(y0/depth)**2))
                    roll=np.cos(np.pi*period*x)*np.exp(-.5*((y0/6.)**2+(x/7.)**2))
                    c=.65*space+.35*roll
                    yield ("roll",axis,speed,broad,period),c*np.exp(-.5*(step*t)**2)
    for length in (.5,1.,2.,4.):
        for rate in (.05,.25,.7,1.25,2.):
            c=np.exp(-.5*((i/length)**2+(j/length)**2))
            yield ("decay",length,rate),c*np.exp(-np.abs(t)*rate)


def coords(mode,strip=False):
    sites=I.sites()[I.arrays()[mode]]
    z=GRID if strip else DEST
    full=np.vstack((sites,z,z-[0,0,1]))
    diff=sites[:,None]-full[None]
    pairs,index=np.unique(diff.reshape(-1,3),axis=0,return_inverse=True)
    return sites,pairs.astype(float),index.reshape(len(sites),len(full))


def normal(g):
    # Flat prior for an unknown common offset. Its integration removes
    # one degree of freedom. Precision annihilates the constant field.
    d=len(g)
    chol=cho_factor(g)
    v=cho_solve(chol,np.eye(d))
    k=v.sum(1)
    u=k/k.sum()
    p=v-np.outer(u,k)
    logdet=2.*np.log(np.diag(chol[0])).sum()+np.log(k.sum())
    return p,logdet,u


def law(mode="Thermal1Now",strip=False,noise=(.00002,.002,.025,.15),keep=None):
    sites,pairs,index=coords(mode,strip)
    n=len(sites)
    held=np.where(sites[:,2]==0)[0]
    for label,k in candidates(pairs):
        v=k[index]
        field=v[:,:n]
        a,b=np.split(v[:,n:],2,axis=1)
        for ridge in noise:
            key=(*label,ridge)
            if keep and not keep(key):
                continue
            p,ld,_=normal(field+ridge*np.eye(n))
            # Leave the entire newest set out of the observed sigma-field.
            # Its innovation and covariance follow from a block inverse.
            cov=np.linalg.inv(p[np.ix_(held,held)])
            gain=(p[:,held]@cov)
            yield key,p,ld,p@(a-b),gain,np.linalg.slogdet(cov)[1]


def direct(x):
    z=x.astype(float)-x.mean(1,keepdims=True,dtype=float)
    r=np.maximum(np.sqrt(np.mean(z*z,1,keepdims=True)),1.e-14)
    return z/r,r


def evaluate(x,part):
    labels,prec,det,gain,cross,log=np.transpose(np.asarray(part,dtype=object))
    z,r=direct(x)
    p=np.stack(prec)
    b=(z@p).transpose(1,0,2)
    energy=(b*z[:,None]).sum(2).clip(1.e-8)
    evidence=-.5*(det.astype(float)[None]+74.*np.log(energy/74.))
    cc=(z@np.stack(cross)).transpose(1,0,2)
    loss=np.square(cc).mean(2)
    y=(z@np.stack(gain)).transpose(1,0,2)*r[:,None]
    return evidence,loss,y


def controls(mode,src,dev):
    from response26.retrospective import SLICES
    import hashlib
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='1a15975c2100c52b50de139a8e5eb8130b27adf5d6ecf2f6a28eeee5d14a73fc'
    g=json.loads((Path(__file__).resolve().parents[1]/'observatory/h22/geometry.json').read_bytes())
    loc={tuple(p):j for j,p in enumerate(g['grid'])}
    pos=[loc[tuple(x)] for x in I.sites()[I.arrays()[mode]]]
    with np.load(src,allow_pickle=False) as z:
        cases={k:(z[k][:,pos],z[k][:,-16:]) for k in ('pressure','maze','ocean','heating')}
    i=I.MODES.index(mode)
    with np.load(dev,allow_pickle=False)as z:
        for key,sl in SLICES.items():
            cases[key]=z["x"][sl,i],z["y"][sl][:,I.CORE]
    return cases


def review(path,src,dev,mode="Thermal1Now"):
    collection=controls(mode,src,dev)
    parts=list(law(mode))
    labels=[p[0] for p in parts]
    from scipy.special import softmax
    records={}
    for name,(x,t) in collection.items():
        if name=="OldDedalus":
            x,t=x[::8],t[::8]
        rms=lambda q:np.linalg.norm(q,axis=-1)
        p,q,y=zip(*[evaluate(x,parts[i:i+40]) for i in range(0,len(parts),40)])
        p,q,y=[np.concatenate(z,1) for z in (p,q,y)]
        score=lambda pred:(1.-rms(t-pred).mean()/rms(t).mean())*100.
        skills=(1.-rms(t[:,None]-y).mean(0)/rms(t).mean())*100.
        bank=[]
        for a,b in ((1.,0.),(.4,0.),(.1,0.),(0.,4.),(.22,3.),(.8,1.)):
            w=softmax(a*p-b*np.log(.01+q),axis=1)
            pred=np.einsum("ib,ibk->ik",w,y)
            best=np.argsort(w.sum(0))[-3:][::-1]
            bank.append([a,b,score(pred),[int(v)for v in best]])
        top=np.argsort(skills)[-4:][::-1]
        print(name,round(skills[top[0]],3),labels[top[0]],
              [round(v[2],2)for v in bank],labels[bank[1][3][0]],flush=True)
        records[name]=dict(best=top.tolist(),risk=skills.tolist(),mixed=bank,
                           votes=np.bincount(np.argmax(p,1),minlength=len(labels)).tolist())
    path.write_text(json.dumps(dict(labels=labels,results=records)))


if __name__=="__main__":
    review(*map(Path,sys.argv[1:4]))
