"""End-to-end tests on fabricated arrays with no access to an actual target."""
from pathlib import Path
import sys
import numpy as np
from . import report as R
S,T=R.S,R.T
A,P,Q,H,G=S.A,S.P,S.Q,S.H,S.G


def prepare(seed=62539):
    rng=np.random.default_rng(seed)
    n=Q.TOTAL
    ext=rng.normal(size=(Q.PUBLIC,160)).astype("f4")*.02
    ext[-176:]*=.0009
    labels=rng.normal(size=(Q.SIGNED,160)).astype("f4")*.02
    mask=rng.random(n)>.62
    old=rng.random((2,S.N,Q.PUBLIC,len(S.Y.LEGACY)))*.04
    case=S.Cases(ext,labels,mask,old)
    inspect=T.Observer(case,ext)
    refs={}
    for m in P.MODES:
        for label in S.R.REF:
            refs[m,label]=rng.normal(size=case.y.shape)*(.01 if label!="Hold" else 0.)
    case.classical(refs)
    return rng,case,inspect,np.r_[ext,labels]


def phantom(arm,rng,target,mode,seed):
    # Distinct logits, weights, policies, signed labels and time scales.
    n=len(target)
    strip=(.5*target+rng.normal(size=target.shape).astype("f4")*.01).astype("f4")
    scale=rng.random(n)
    fields=dict(deep=strip[:,S.I.CORE],factor=scale,strip=strip[:Q.PUBLIC])
    if arm in P.ADDED:
        y=rng.normal(size=(n,16)).astype("f4")*.017
        fields.update(logits=rng.normal(size=(n,9)).astype("f4"),base=y,
                      update=fields["deep"].astype(float)-y)
    if arm==P.NOMINEE:
        raw=rng.random((n,54))
        raw[:,0]=scale
        raw[:,1]*=4.
        raw[:,2]=np.maximum(1.,raw[:,1])**-2.
        raw[:,8:13]=raw[:,18:23]=raw[0,8:13]
        raw[:,26:29]=raw[0,26:29]
        p=rng.normal(size=(Q.PUBLIC,160)).astype("f4")
        p[:,S.I.CORE]=fields["base"][:Q.PUBLIC]
        info=(rng.normal(size=(Q.PUBLIC,547))*.21).astype("f4")
        info[:,-3:]=rng.uniform(.075,.99,size=(Q.PUBLIC,3))
        fields.update(features=raw,law=info,baseline=p)
    A.verify(fields,arm)
    return fields


def quick():
    rng,c,d,y=prepare()
    pair=[phantom(P.NOMINEE,rng,y,m,0)for m in P.MODES]
    c.fit(P.NOMINEE,0,pair)
    d.add(P.NOMINEE,0,pair)
    # Direct nested reference calculations in chronological order.
    for k in range(S.L):
        for j,adjusted in enumerate([False,True]):
            raw=pair[k-1] if k else None
            def get(i):
                if raw is not None:
                    return raw["deep"][i].astype(float)*(raw["factor"][i] if adjusted else 1.)
                q=pair[int(c.mask[i])]
                return q["deep"][i].astype(float)*(q["factor"][i] if adjusted else 1.)
            r=[np.linalg.norm(get(i)-c.y[i])/4. for i in range(S.PUBLIC)]
            np.testing.assert_allclose(c.field[k,0,:,j],r,rtol=1.e-12)
            for f in range(3):
                for a in (0,99,223):
                    value=np.zeros((2,3))
                    for t in range(8):
                        start=S.PUBLIC+4*((f*S.NF+a)*8+t)
                        q=np.stack([get(i)-c.y[i]for i in range(start,start+4)])
                        h=np.array([[-1,1,-1,1],[1,1,-1,-1],[-1,1,1,-1]])*.25
                        value[t%2]+=np.square(h@q).sum(1)
                    np.testing.assert_allclose(c.contrast[k,0,f,a,:,:,j],value,rtol=1.e-12)
    print("natural-order policy, raw and adjusted, three contrasts, age and phase passed",flush=True)


def complete(path,draws=128,full=False):
    # Reuse simulated copies for speed, but retain differences between
    # arms, seeds, numerical, historical and adaptive alternatives.
    rng,c,d,y=prepare()
    for i in range(S.N):
        pair=[phantom(P.NOMINEE,rng,y,m,i)for m in P.MODES]
        for j,arm in enumerate(P.ALL):
            if full or j==0:
                if j:
                    pair=[phantom(arm,rng,y,m,i)for m in P.MODES]
                c.fit(arm,i,pair)
                d.add(arm,i,pair)
            else:
                x=np.s_[2*j:2*j+2]
                coeff=.94+.06*j/len(P.ALL)
                c.field[:,i,:,x]=c.field[:,i,:,:2]*coeff
                c.contrast[:,i,...,x]=c.contrast[:,i,...,:2]*coeff**2
                c.choices[i,x]=1
                d.done[i,j]=1
        print("synthetic",i,flush=True)
    if not full:
        d.paths[:,1:-1]=d.paths[:,:1]
        d.deep[:,1:]=d.deep[:,:1]
    for clock in P.CLOCKS:
        folder=path/clock
        c.finish(folder)
        d.save(folder)
        names=sorted(p.name for p in folder.glob("*.npy"))
        assert names==sorted(T.FILES+("choice.npy","field.npy","contrast.npy"))
        H.receipt(folder/"verified.json",dict(code="toy",commitment="demo",packet="mock",
                   clock=clock,files={k:A.stamp(folder/k)for k in names}))
    R.evaluate(path,path/"report","toy","demo","mock",draws)
    R.package(path/"report",path/"demo.zip")


if __name__=="__main__":
    quick()
    if len(sys.argv)>1:
        complete(Path(sys.argv[1]),int(sys.argv[2]),"--full" in sys.argv)
