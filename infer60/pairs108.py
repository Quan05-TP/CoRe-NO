"""Scores and paired uncertainty for the separate analytic interventions."""
from pathlib import Path
import sys,time
import numpy as np
from . import estimate108 as e,reduce108 as r
from .registry import ar,table
s=r.s
LAWS=s.d.PAIRED
CASES=s.d.SCENARIO
WIDTH=(4.8,8.,12.,16.)
SEED=10807244
PRIMARY=(s.MAIN,"H106_NoTransfer","H106_NoState","H106_NoScale","H106_NoComponent",
         "H106_Raw","H106_Grid","Ref_Trace","Zero")


def draw(size,law,g):
    rng=np.random.default_rng(SEED+100*g+LAWS.index(law))
    # Same law, gap and position share the same source of randomness
    # across interventions. Preserve all four design strata.
    x=np.empty((size+1,128))
    for i in range(4):x[:,i::4]=e.counts(rng,size,32)
    return x


def arrays(data,who):
    # View of [pairs, slot, trait, reader] at the primary clock.
    v=data["num"][:,:,e.T]
    num=np.take(v,who,axis=-1)
    den=data["den"]
    assert den.shape==(128,6)
    # Each denominator matches the associated numerator. Dividing by
    # the response contrast is reserved for the contrast error.
    assert num.shape==(128,8,6,len(who))
    return num,den


def statistic(x,b,u,v):
    # Slot weights and case weights shared across all models.
    m=(u[:,:,None]*v[:,None,:]).reshape(len(u),-1)
    a=(m@x.reshape(m.shape[1],-1)).reshape(len(u),*x.shape[2:])
    h=(u@b)*v.sum(-1)[:,None]
    score=r.div(a,h[...,None])
    lower=r.div(h[:,3],h[:,0])
    value=score[:,0,0]
    out=dict(primary=value,lower=lower,below=lower-value,
        swap=score[:,1,0]-value,recovered=1.-score[:,3,0],move=score[:,2,0],
        direction=score[:,4,0],agreement=score[:,5,0])
    for j,method in enumerate(PRIMARY[1:],1):
        out[method]=score[:,0,j]-value
    return out


def uncertainty(data,labels,law,g,size,v):
    who=[labels.index(k)for k in PRIMARY]
    u=draw(size,law,g)
    x,b=arrays(data,who)
    combined={}
    for i in range(0,size+1,e.SIZE):
        seq=slice(i,i+e.SIZE)
        for k,a in statistic(x,b,u[seq],v[seq]).items():combined.setdefault(k,[]).append(a)
    return {k:np.concatenate(z)for k,z in combined.items()}


def panel(data,labels,law,case,g):
    num,den,peak=data["num"],data["den"],data["peak"]
    assert num.shape==(128,8,3,6,len(labels)) and np.isfinite(num).all()
    # A difference for bitwise-identical inputs reveals numerical
    # non-equivariance or a request-order bug, never extra information.
    vals=[]
    bywidth=[]
    for width in (None,*range(4)):
        ix=slice(None) if width is None else slice(width,None,4)
        z=num[ix].sum(0).mean(0)
        d=den[ix].sum(0)
        score=r.div(z,d[None,:,None])
        lower=float(r.div(d[3],d[0]))
        assert np.allclose(score[:,0,labels.index("Zero")],1.)
        for j,clock in enumerate(r.CLOCKS):
            common=dict(gap=g,scenario=case,law=law,clock=clock,n=len(num[ix]),lower=lower)
            if width is None:
                for h,a in enumerate(labels):
                    vals.append(dict(**common,reader=a,**dict(zip(r.TRAITS,score[j,:,h])),
                               peak=peak[:,j,h].max()))
            elif j==e.T:
                for name in PRIMARY:
                    bywidth.append(dict(**common,reader=name,width=WIDTH[width],
                               **dict(zip(r.TRAITS,score[j,:,labels.index(name)]))))
    return vals,bywidth


def analysis(root,home,seal):
    labels=tuple(s.get(home,seal)["readers"])
    rng=np.random.default_rng(SEED)
    v=e.counts(rng,e.DRAWS,8)
    allresults=[]
    subset=[]
    resamples=[]
    summaries=[]
    for g in s.d.GAPS:
        for case in CASES:
            avg={}
            points=[]
            start=time.time()
            for law in LAWS:
                data=r.item(home/r.RED,f"{law}_{case}_{g}",seal)
                small,w=panel(data,labels,law,case,g)
                points.append(small)
                allresults.extend(small)
                subset.extend(w)
                row=uncertainty(data,labels,law,g,e.DRAWS,v)
                for k,z in row.items():
                    resamples.append(dict(gap=g,scenario=case,law=law,quantity=k,**e.bounds(z)))
                    avg.setdefault(k,[]).append(z)
                del data
            for k,seq in avg.items():
                x=np.mean(seq,axis=0)
                resamples.append(dict(gap=g,scenario=case,law="Mean",quantity=k,**e.bounds(x)))
            # Equal weights for laws, never pool the energy of unrelated laws.
            for arm in zip(*points):
                assert len({(a["reader"],a["clock"])for a in arm})==1
                a=arm[0]
                q=dict(gap=g,scenario=case,clock=a["clock"],reader=a["reader"],
                     **{k:np.mean([f[k]for f in arm]) for k in ("lower",*r.TRAITS)},
                     peak=max(f["peak"]for f in arm))
                summaries.append(q)
                if q["clock"]=="time" and q["reader"]==s.MAIN:
                    np.testing.assert_allclose(q["error"],np.mean(avg["primary"],0)[0],rtol=1.e-10)
                    np.testing.assert_allclose(q["lower"],np.mean(avg["lower"],0)[0],rtol=1.e-10)
                    print("paired",g,case,q["error"],q["lower"],q["swapped"],q["contrast"],
                          q["peak"],round(time.time()-start,1),flush=True)
    for k,v0 in (("pairs",allresults),("laws",summaries),("strata",subset),("joint",resamples)):
        table(root/(k+".csv"),v0)
    unseen=[q for q in allresults if q["scenario"]=="Unseen"]
    print("negative",max(q["peak"]for q in unseen),max(q["move"]for q in unseen),
          min(q["error"]-q["lower"]for q in unseen),flush=True)
    print("end pairs",flush=True)


if __name__=="__main__":
    job,home,key=sys.argv[1:]
    analysis(Path(job),Path(home),key)
