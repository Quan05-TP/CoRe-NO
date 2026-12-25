"""Source-only decision in a finite set of observable actions.

Use the expected gradient at the zero increment to assess whether
an output direction is useful. The full distribution of gradients is
needed because the score is a norm, not a squared loss. Estimate both
improvement and downside from separate calibration examples.
"""
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesRegressor
from . import study as S
from aperture32 import gaussian as G,data as D

OPTIONS=(0.,.1,.25,.5,.75,1.,1.15)


def cos(x,y):
    return np.mean(x*y,axis=1)/np.maximum(G.rms(x)*G.rms(y),1.e-24)


def derivatives():
    pos=D.GRID[D.FIXED]
    q={tuple(g):j for j,g in enumerate(pos)}
    left,right=np.asarray([(q[i,j,t],q[i,j,t-1])for i,j,t in pos
                           if (i,j,t-1)in q]).T
    return left,right


def groups():
    t=D.GRID[D.FIXED]
    s=np.array([j for j in range(len(t))if t[j,2]==0])
    coord=[t[s,0],t[s,1]]
    return s,np.array([(a<5)for a in coord]+[(a>=15)for a in coord])


def summary(x,p):
    # No coordinates other than the 75-scalar design. One row is one
    # observation. No statistic across inferences is computed.
    a,b=derivatives()
    x=x.astype(float)
    z=x-x.mean(1,keepdims=True)
    v=x[:,a]-x[:,b]
    scale=G.rms(z).clip(1.e-20)
    rate=G.rms(v).clip(1.e-20)
    row=z/scale[:,None]
    change=v/rate[:,None]
    s,g=groups()
    h=row[:,s]
    blocks=[h[:,v]for v in g]
    side=np.stack([q.mean(1)for q in blocks],1)
    spread=np.stack([q.std(1)for q in blocks],1)
    positions=D.GRID[D.FIXED]
    ids={tuple(val):i for i,val in enumerate(positions)}
    order=np.asarray([ids[i,j,-1]for i,j,k in positions[s]])
    assert np.array_equal(positions[order]+[0,0,1],positions[s])
    slope=x[:,s]-x[:,order]
    loc=G.rms(slope).clip(1.e-20)
    grad=np.stack([G.rms(slope[:,v])for v in g],1)/loc[:,None]
    ratio=(rate/scale).clip(1.e-15,1.e12)
    phi=[ratio,np.log(ratio),G.rms(side),side[:,2:]-side[:,:2],
         spread,grad,loc/rate,cos(z[:,a],z[:,b]),cos(z[:,a],v),
         G.rms(change**2),G.rms(row**2),np.abs(row).max(1),
         np.abs(change).max(1),np.mean(row**3,1),np.mean(change**3,1)]
    y=p.astype(float)/rate[:,None]
    glob=y.mean(1)
    d=y.reshape(-1,4,4)
    # Depend only on the actual point estimate for parity across
    # the direct, phased, neural and unstructured baselines.
    phi.extend([G.rms(y),np.abs(glob),G.rms(d.mean(1)),G.rms(d.mean(2)),
          G.rms(np.diff(d,axis=1).reshape(-1,12)),G.rms(np.diff(d,axis=2).reshape(-1,12)),
          cos(d[:,:,0],d[:,:,-1]),cos(d[:,0,:],d[:,-1,:])])
    f=np.column_stack(phi).clip(-50.,50.)
    assert np.isfinite(f).all()
    return f,rate



def feedback(y,p):
    a=G.rms(y)
    err=G.rms(y[:,None]-p[:,None]*np.array(OPTIONS)[None,:,None])
    win=(err[:,5]<a).astype(float)
    first=cos(y,p)
    return np.column_stack([a[:,None]-err,win,first])


def train(samples,seed=330721,trees=80):
    # Each flow family receives mass one, split among its panels.
    # The three acoustic panels receive combined mass one.
    z=[]
    for label,(x,y),p in samples:
        f,t=summary(x,p)
        d=feedback(y,p)
        d[:,:len(OPTIONS)]/=np.mean(G.rms(y))
        mass=(1./24 if label.startswith("Width")else
              1./6 if label.startswith("flow")else 1./3)
        w=np.full(len(y),mass/len(y))
        z.append((f,d,w))
    a,b,w=map(np.concatenate,zip(*z))
    w=w/w.sum()
    prior=np.average(b,weights=w,axis=0)
    model=ExtraTreesRegressor(n_estimators=trees,n_jobs=1,max_features=.78,max_depth=13,
                min_samples_leaf=112,random_state=seed)
    model.fit(a,b,sample_weight=w)
    return model,prior


def decisions(model,prior,x,p):
    f,t=summary(x,p)
    v=model.predict(f)
    index=v[:,:len(OPTIONS)].argmax(1)
    a=np.array(OPTIONS)[index]
    return a,v[:,5],v[:,-2],v[:,-1]


def metrics(k,x,y,p,model,prior):
    a,expect,prob,grad=decisions(model,prior,x,p)
    e=G.rms(y)
    r=G.rms(p-y)
    q=a[:,None]*p
    l=G.rms(q-y)
    target=(r<e).astype(float)
    def skill(z):return 100.*(1.-z.mean()/e.mean())
    def brier(z):return np.mean((target-z)**2)
    hard=(grad>0.)&(expect>0.)
    return dict(panel=k,n=len(y),raw=skill(r),policy=skill(l),mean_scale=a.mean(),
        use=(a>0.).mean(),threshold=skill(np.where(hard,r,e)),truth=target.mean(),
        estimate=prob.mean(),brier=brier(prob),constant=brier(prior[-2]),
        angular=grad.mean(),meanCos=cos(y,p).mean(),gain=expect.mean(),
        modelUse=hard.mean(),scaleConstant=OPTIONS[np.argmax(prior[:len(OPTIONS)])])


def run(root,older,folder,dest,models,seed=330409,trees=80):
    tests=list(S.tests(root,older))
    rows=[]
    for name in models:
        path=folder/(name+"_"+str(seed)+".npz")
        with np.load(path)as z:
            for metric in ("fixed","time"):
                samples=[]
                trial=[]
                for split,k,(x,y),g in tests:
                    p=z[metric+split+k][:,:16].astype(float)
                    v=k,(x,y.astype(float)),p
                    if split in ("Cal","Width"):samples.append(v)
                    else:trial.append(v)
                with threadpool_limits(1):
                    m,pr=train(samples,trees=trees)
                    for k,(x,y),p in trial:
                        r=metrics(k,x,y,p,m,pr)
                        rows.append(dict(model=name,budget=metric,seed=seed,**r))
                print("value",name,metric,len(rows),flush=True)
    G.save(dest,rows)
