"""Learn value of a measurement action from the 16 common readings.

This assumes an addressable history. The pilot includes time zero.
All earlier values in an action are retrieved from a historical buffer.
It is a bandwidth comparison, not real-time deployment of new sensors.
"""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from . import data as D, gaussian as G

ACTIONS=("fixed","Tracks","Spectral","TracksA")
SEEDS=(324701,324749,324839)


def inputs(x,native=False):
    assert x.ndim==2 and x.shape[1]==16
    x=x.astype(np.float64)
    m=x.mean(1,keepdims=True)
    s=x.std(1,keepdims=True).clip(1.e-12)
    u=(x-m)/s
    v,w=u[:,:8],u[:,8:]
    d=v-w
    r=G.rms(d)[:,None].clip(1.e-12)
    a=d/r
    def contrasts(t):
        q=t.reshape(-1,4,2)
        b=q.mean(-1)
        f=q[:,:,0]-q[:,:,1]
        aligned=(b[:,0]-b[:,1])
        across=(b[:,2]-b[:,3])
        return np.column_stack((np.abs(f),G.rms(f),G.rms(b),
                   np.abs(aligned),np.abs(across),np.abs(aligned*across),
                   abs(b.mean(1)),np.abs(b[:,::2]-b[:,1::2])))
    h=np.column_stack((r,np.log(r),np.abs(a).max(1),
          (a*v).mean(1),(v*w).mean(1),G.rms(v),G.rms(w),
          contrasts(v),contrasts(w),contrasts(a)))
    if native:h=np.column_stack((h,m,np.abs(m),s))
    return h


def pop(k):
    return 1./6. if k.startswith("flow")else 1./3.


def load(root,model,seed,budget,split):
    obj=root/"shared"/f"{model}_{seed}.npz"
    with np.load(obj)as f:
        cases=G.chunks(root,"Cal")if split=="Cal"else G.combined(root)
        for k,(x,y),g in cases:
            pred=np.stack([f[budget+split+k+j]for j in ACTIONS],axis=1)
            yield k,(x[:,D.START],y.astype(float),pred.astype(float)),g


def train(cal,seed,trees=96):
    # Conditional expected *benefit*, retaining the loss scale of
    # each source panel. Global risk gives equal mass to each of
    # two physical groups. A tree can learn where the sign changes.
    base=[]
    for k,(x,y,p),g in cal:
        err=G.rms(y[:,None]-p)
        ref=G.rms(y).mean()
        gap=(err[:,:1]-err)/ref
        mass=np.full(len(y),pop(k)/len(y))
        base.append((x,gap,mass))
    x,gain,w=map(np.concatenate,zip(*base))
    global_choice=np.average(gain,weights=w,axis=0)
    policies={}
    for native in (True,False):
        reg=ExtraTreesRegressor(n_estimators=trees,n_jobs=1,random_state=7291+seed,
                   max_depth=12,max_features=.6,min_samples_leaf=160)
        reg.fit(inputs(x,native),gain,sample_weight=w)
        policies[native]=reg

    def select(x):
        n=len(x)
        # All five decisions use the same bank of action-conditioned
        # forecasts downstream. The selector never sees that bank.
        z={k:reg.predict(inputs(x,k))for k,reg in policies.items()}
        return dict(constant=np.full(n,int(np.argmax(global_choice))),
                    relative=np.argmax(z[False],1),native=np.argmax(z[True],1),
                    combined=np.argmax(z[False]+z[True],1),
                    shrunk=np.argmax(z[False]+z[True]+global_choice[None],1))
    return select,global_choice


def run(root,dest,models=("Shared","Units"),seeds=SEEDS):
    rows=[]
    out={}
    with threadpool_limits(1):
        for model in models:
            for seed in seeds:
                for budget in ("fixed","time"):
                    policy,value=train(load(root,model,seed,budget,"Cal"),seed)
                    print(model,seed,budget,"source gain",np.round(value*100.,2),flush=True)
                    for panel,(x,y,p),g in load(root,model,seed,budget,"Eval"):
                        n=len(y)
                        choose=policy(x)
                        for i,act in enumerate(ACTIONS):choose[act]=np.full(n,i)
                        err=G.rms(p-y[:,None,:])
                        choose["clairvoyant"]=np.argmin(err,axis=1)
                        choose["random"]=np.random.default_rng(5801+seed).integers(len(ACTIONS),size=n)
                        for name,sel in choose.items():
                            q=p[np.arange(n),sel]
                            f=G.stats(y,q)
                            hit=np.bincount(sel,minlength=len(ACTIONS))/n
                            data=dict(zip(ACTIONS,hit))
                            rows.append(dict(seed=seed,model=model,budget=budget,panel=panel,
                                        decision=name,**f,**data))
                            out[model+str(seed)+budget+panel+name]=sel.astype("u1")
    G.save(dest,rows)
    np.savez(root/"actions.npz",**out)
    return rows
