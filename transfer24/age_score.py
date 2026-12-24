"""Locked evaluation of the signed-response experiment."""
import json,csv,sys
from pathlib import Path
import numpy as np
from . import age_proof as P
F,A,M,B,Z=P.F,P.A,P.M,P.B,P.Z
G,D=A.G,A.D
NAMES=P.NAMES
MATCH=len(M.ARMS)
PRIMARY=NAMES.index(M.PRIMARY)
METRICS=("ordinary","signed","width")
POWER=np.array([.5,1.,1.])
STRATA=16
REPS=10000


def targets(root):
    idx=D.INJECT+np.array(G.WINDOWS)
    t=[]
    for i in range(G.COUNTS["test"]):
        G.validate(root,"test",i)
        with np.load(G.location(root,"test",i),allow_pickle=False)as a:
            w=a["frame"]
            y=w[:,:,idx+2,8:12,8:12]-w[:,:,idx+1,8:12,8:12]
            t.append(y.transpose(0,2,1,3,4))
    return np.stack(t).reshape(-1,16).astype(float)


def split(v):
    a=v.reshape(-1,2,2,2,2,*v.shape[1:])
    e=(a[:,:,:,:,1]-a[:,:,:,:,0])*.5
    return a.reshape(*a.shape[:3],4,*v.shape[1:]),e,e[:,:,:,0:1]-e[:,:,:,1:2]


def moments(y,p):
    # [start,grid,age,reader,measure,truth/forecast/cross].
    # Accumulate in float64, then pair differences by block.
    z=[]
    for t,v in zip(split(y),split(p)):
        a=np.sum(t*t,axis=(3,-1))[...,None]
        b=np.sum(v*v,axis=(3,-1))
        c=np.sum(t[...,None,:]*v,axis=(3,-1))
        z.append(np.stack([np.broadcast_to(a,b.shape),b,c],-1))
    return np.stack(z,-2)


def stats(q):
    a,b,c=np.moveaxis(q,-1,0)
    raw=(a+b-2.*c).clip(0.)/a.clip(1.e-30)
    gain=100.*(1.-raw**POWER)
    r=np.sqrt(b/a.clip(1.e-30))
    cos=c/np.sqrt(a*b).clip(1.e-30)
    return gain,r,cos


def resample(n,batch,random):
    if n%STRATA:
        raise ValueError("incomplete crossing")
    k=n//STRATA
    v=random.multinomial(k,np.ones(k)/k,(batch,STRATA))
    return v.transpose(0,2,1).reshape(batch,n)


def bootstrap(q,reps=REPS):
    # Only matched signed scores need the large paired bootstrap.
    n,k,h,d=q.shape
    if d!=3:
        raise ValueError("moments")
    rng=np.random.default_rng(761025)
    rows=[]
    for j in range(0,reps,125):
        m=min(125,reps-j)
        wt=resample(n,m,rng)
        seeds=rng.multinomial(k,np.ones(k)/k,m)
        v=(wt@q.reshape(n,-1)).reshape(m,k,h,3)
        a,b,c=np.moveaxis(v,3,0)
        g=100.*((2.*c-b)/a.clip(1.e-30))
        rows.append((seeds[:,:,None]*g).sum(1)/k)
    return np.concatenate(rows)


def compare(z,b,primary=PRIMARY):
    n=z.shape[1]
    arms=np.arange(n)!=primary
    avg=z.mean(0)
    rest=np.flatnonzero(arms)
    top=rest[avg[arms].argmax()]
    seed=z[:,primary]-z[:,arms].max(1)
    base=b[:,primary]
    diff=base[:,None]-b
    gap=base-b[:,arms].max(1)
    lo,hi=np.quantile(gap,[.025,.975])
    low,high=np.quantile(diff,[.025,.975],axis=0)
    # Single-step simultaneous (unstudentized) radii for fixed contrasts.
    delta=avg[primary]-avg
    critical=np.quantile(np.max(abs(diff-delta),axis=1),.95)
    samples=[]
    for i in rest:
        samples.append(dict(method=NAMES[i],gain=delta[i],low=low[i],high=high[i],
                         sim_lo=delta[i]-critical,sim_hi=delta[i]+critical,
                         wins=int((z[:,primary]>z[:,i]).sum())))
    summary=dict(method=NAMES[primary],control=NAMES[top],skill=avg[primary],
             comparator=avg[top],delta=delta[top],low=lo,high=hi,
             wins=int((seed>0.).sum()),minimum=seed.min(),stable=bool(lo>0. and np.all(seed>0.)))
    return summary,samples


def output(d,name,rows):
    if not rows:
        raise ValueError("empty")
    with (d/(name+".csv")).open("w",encoding="utf-8",newline="")as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def signature(z):
    a,b,c=stats(z)
    return dict(skill=a,scale=b,angle_cos=c)


def summarize(q,identity):
    resolution=("pooled","96x64","120x80")
    times=("pooled","3","7")
    rows=[]
    for ix,g in enumerate(resolution):
        for j,t in enumerate(times):
            v=q[:,slice(ix-1,ix)if ix else slice(None),slice(j-1,j)if j else slice(None)]
            r=signature(v.sum((0,1,2)))
            for k,name in enumerate(NAMES):
                for a,measure in enumerate(METRICS):
                    row={s:vals[:,k,a].mean()for s,vals in r.items()}
                    rows.append(dict(**identity,grid=g,age=t,method=name,measure=measure,**row))
    return rows


def gather(root,pin,ledger,y,mode,budget):
    source=A.digest(Z.data(root,"test",mode)[0])
    q=np.empty((G.COUNTS["test"],2,2,8,len(NAMES),3,3))
    cost=[]
    for i in range(8):
        p,fees=P.read(P.file(root,mode,i,budget),pin,ledger,mode,i,budget,source)
        for k in range(0,len(y),1024):
            q[k//16:(k+1024)//16,:,:,i]=moments(y[k:k+1024],p[k:k+1024])
        for j in range(len(NAMES)):
            if not np.allclose(F.scores(y,p[:,j]),stats(q[:,:,:,i,j].sum((0,1,2)))[0],
                               atol=1.e-8,rtol=1.e-9):
                raise ArithmeticError("score mismatch")
        for name,time in fees["matched"].items():
            cost.append(dict(mode=mode,budget=budget,seed=i,method=name,
                           selected=time[0],last_step=time[1],last_cpu=time[2],
                           total_cpu=time[3],test_cpu=time[4]))
        del p
    return q,cost


def run(root,blind,d):
    pin,ledger=P.verify(root,blind)
    d.mkdir(parents=True,exist_ok=True)
    y=targets(root)
    seeds,main,cost,slices,contrasts=[],[],[],[],[]
    for m in B.MODES:
        for b in Z.BUDGET:
            ident=dict(mode=m,budget=b)
            q,fees=gather(root,pin,ledger,y,m,b)
            cost.extend(fees)
            slices.extend(summarize(q,ident))
            z=q.sum((1,2))
            point=stats(z.sum(0))[0]
            for i,case in enumerate(point):
                for k,name in enumerate(NAMES):
                    seeds.append(dict(**ident,seed=i,method=name,**dict(zip(METRICS,case[k]))))
            blocks=z[:,:,:MATCH,1,:]
            np.savez_compressed(d/(m+"_"+b+".npz"),names=NAMES[:MATCH],
                                blind=blind,blocks=blocks)
            u=bootstrap(blocks)
            row,rows=compare(point[:,:MATCH,1],u)
            main.append(dict(**ident,**row))
            contrasts.extend([dict(**ident,**r)for r in rows])
            print(m,b,row,flush=True)
            del q
    for k,rows in zip(("main","comparisons","seeds","charges","slices"),
                      (main,contrasts,seeds,cost,slices)):
        output(d,k,rows)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
