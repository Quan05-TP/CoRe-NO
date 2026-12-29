"""Out-of-fold decision diagnostics on the old CUT panels.

Every cost is precomputed on an archived reader. The policy observes
only a subset of the four-action catalogue. It fits on other groups
either in the same panel or on other panels. Neither analysis is a
new prospective result. No test-time truth or reconstruction is used
to choose a purchase. The experiment is independent of family labels
at prediction time and is not an equal-compute contest.
"""
import sys,time
from pathlib import Path
import numpy as np
from .sequential import Ledger,tree
from .branch_responses import READERS,SEEDS,CLOCKS,d,stamp,get,load,read,GAPS
from .span_score import rows
from .cut_plan import SITES

def rms(v):
    return np.sqrt(np.mean(np.square(v),axis=1,keepdims=True))


def feature(x,ticks,gap,route,index):
    """Dimensionless statistics of purchased spatial levels and secants."""
    r,b=tree(gap)
    node=r if index<0 else b[route][0][index]
    assert x.shape[1]==len(node.points)
    tx=sorted(set(q[2] for q in node.points))
    xy=np.array([q[:2]for q in node.points if q[-1]==0],float)+.5
    dt=np.diff(ticks[:,np.array(tx)+4])
    assert (dt>0).all()
    a=x.astype("d").reshape(len(x),len(tx),-1)
    a=a-a.mean((1,2),keepdims=True)
    amplitude=rms(a.reshape(len(x),-1)).clip(min=1.e-15)
    delta=np.diff(a,axis=1)/(np.diff(tx)[None,:,None])
    speed=rms(delta.reshape(len(x),-1))
    unit=speed+.01*amplitude
    power=lambda y:np.log(1.e-5+np.maximum(0.,y))
    rate=power(speed/amplitude)
    values=[rate,rate**2,np.maximum(-2.,rate),np.abs(rate+.5)]
    # The two spacing layouts have the same nine-site support at the root.
    # Distances are in target grid units, not physical units.
    i,j=np.triu_indices(len(xy),1)
    dist=np.linalg.norm(xy[i]-xy[j],axis=1)
    terms=[]
    for k,v in enumerate([a[:,0],a[:,-1],(a[:,-1]-a[:,0])/(tx[-1]-tx[0])] +
                         ([delta[:,1],delta[:,1]-delta[:,0]] if len(tx)==3 else [])):
        scale=amplitude if k<2 else unit
        z=v/scale
        size=rms(z)+1.e-5
        s=z/size
        near=(s[:,i]-s[:,j])/dist
        masks=[dist<=4.,(dist>4.)&(dist<=2*(gap+1.5)-.1),dist>=2*(gap+1.5)-.1]
        local=power(rms(near[:,masks[0]]))
        terms.extend([power(size),s.mean(1,keepdims=True)**2,np.abs(s).max(1,keepdims=True),
                      np.mean(s**4,axis=1,keepdims=True),local,local**2])
        terms.extend(power(rms(near[:,m]))for m in masks[1:]if m.any())
        centered=s-s.mean(1,keepdims=True)
        moment=(centered @ xy)/(len(xy)*(gap+1.5))
        terms.append((moment**2).sum(1,keepdims=True))
        if k==0:
            origin=s
            base=near
        else:
            terms.extend([(origin*s).mean(1,keepdims=True),
                   ((base[:,masks[0]]*near[:,masks[0]]).mean(1,keepdims=True)/
                   (rms(base[:,masks[0]])*rms(near[:,masks[0]])+1.e-6))])
    return np.hstack(values+terms),unit


def full_features(panel,gap):
    a=read(panel[0],panel[1])
    raw=a["x"]
    t=a["t"]
    ledger=Ledger(gap,raw,t)
    rr=np.arange(len(raw))
    root,paths=tree(gap)
    ledger.buy(rr,root)
    f={-1:feature(ledger.seen(rr,root),t,gap,"space",-1)}
    # Independent environments for training each potential second-stage policy.
    for p,(mid,end) in paths.items():
        for j,q in enumerate(mid):
            ledger=Ledger(gap,raw,t)
            ledger.buy(rr,root)
            ledger.buy(rr,q)
            f[p,j]=feature(ledger.seen(rr,q),t,gap,p,j)
    return a,f


def make_data(root,cut):
    assert stamp(cut/"manifest.json")==d.REF
    data={}
    for k in d.PANELS:
        proof=get(root/(k+".json"))
        assert tuple(proof["models"])==READERS and tuple(proof["seeds"])==SEEDS and tuple(proof["ticks"])==CLOCKS
        r=load(root/(k+".npz"),proof["hash"])
        for g,gap in enumerate(GAPS):
            a,x=full_features((cut,k),gap)
            ix,group=np.unique(a["unit"],return_inverse=True)
            # Hash-independent per-group splitting. All windows sharing the group stay together.
            group=group.ravel()
            fold=np.random.default_rng(123874+g).permutation(len(ix))[group]%4
            data[k,gap]=dict(x=x,raw=a["x"],ticks=a["t"],group=group,fold=fold,
                              loss=r["cost"][:,:,:,g],den=r["den"],panel=k)
    return data


def regressor(x,y,w,method):
    assert np.isfinite(y).all() and np.isfinite(x).all()
    if method=="forest":
        from sklearn.ensemble import ExtraTreesRegressor
        obj=ExtraTreesRegressor(n_estimators=24,min_samples_leaf=48,max_features=.5,
                    max_depth=8,n_jobs=1,random_state=707109)
        obj.fit(x,y,sample_weight=w)
        def apply(u):return obj.predict(u).reshape(len(u),-1)
        return apply
    if method=="simple":
        estimate=np.average(y,axis=0,weights=w)
        return lambda u:np.tile(estimate,(len(u),1))
    assert method in ("ridge","power","kernels")
    p=4 if method=="power" else x.shape[1]
    scale=x[:,:p].std(0).clip(.0001,None)
    center=x[:,:p].mean(0)
    r=np.random.default_rng(97001).normal(size=(p,112))/np.sqrt(p)
    def transform(a):
        t=((a[:,:p]-center)/scale).clip(-4.,4.)
        if method=="kernels":t=np.column_stack((t,np.cos(t@r),np.sin(t@r)))
        return np.column_stack((np.ones(len(t)),t))
    a=transform(x)
    weighted=a.T*w
    b=weighted@a
    b[1:,1:]+=np.eye(b.shape[0]-1)*w.sum()*.22
    q=np.linalg.solve(b,weighted@y)
    return lambda u:transform(u)@q


def history(data,k,gap,scope):
    same=data[k,gap]
    if scope=="transfer":
        yield [(data[p,gap],slice(None))for p in d.PANELS if p!=k],np.arange(len(same["raw"]))
    elif scope=="group":
        for j in range(4):
            a,b=map(np.flatnonzero,(same["fold"]!=j,same["fold"]==j))
            assert len(b)>0 and not set(same["group"][a]).intersection(same["group"][b])
            yield [(same,a)],b
    else:raise ValueError(scope)


def merge(history,model,clock):
    def cat(k):return np.concatenate([a[k][ii]for a,ii in history])
    f={q:(np.concatenate([a["x"][q][0][j]for a,j in history]),
          np.concatenate([a["x"][q][1][j]for a,j in history]))for q in history[0][0]["x"]}
    y=np.concatenate([a["loss"][:,model,clock].mean(0)[ii,:,0]for a,ii in history])
    # The folds are local to their own panel. A group and all its windows
    # always get the same inner fold when fitting a second-stage critic.
    label=cat("fold")
    weight=np.concatenate([np.full(len(a["raw"][ii]),1/a["den"][ii,0].sum())for a,ii in history])
    return f,y,label,weight


def learn(x,y,groups,weight,method,route):
    """Fit the second purchase, then learn its conditional value out of fold."""
    assert route in ("space","time","direct")
    def fit(key,values,train=slice(None)):
        z,u=x[key]
        # Each comparison is in units of a *shared observed* norm. Weight
        # by that same norm to recover an absolute loss contrast.
        amount=np.maximum(u,1.e-10)
        normalized=(values/amount).clip(-40.,40.)
        return regressor(z[train],normalized[train],(weight*amount[:,0])[train],method)
    alt={}
    if route=="direct":
        root=fit(-1,y-y.mean(1,keepdims=True))
    else:
        q=np.empty((len(y),2))
        for j in range(2):
            pair=[[0,1],[2,3]] if route=="space"else[[0,2],[1,3]]
            a,b=pair[j]
            advantage=y[:,a:a+1]-y[:,b:b+1]
            key=(route,j)
            alt[j]=fit(key,advantage)
            for group in np.unique(groups):
                test=groups==group
                boot=fit(key,advantage,~test)
                prefer=(boot(x[key][0][test])[:,0]>0)
                q[test,j]=np.where(prefer,y[test,b],y[test,a])
        root=fit(-1,q[:,0:1]-q[:,1:2])
    def decide(z,t,g,via,index):
        if route=="direct":
            # Two purchases follow the action selected from the initial 18.
            # Re-extract exactly those values when implementing the second purchase.
            if index>=0:
                r,paths=tree(g)
                mid=paths[via][0][index]
                z=z[:,[mid.points.index(k)for k in r.points]]
            a=root(feature(z,t,g,via,-1)[0]).argmin(1)
            assert via=="space"
            if index>=0:assert np.all(a//2==index)
            return a//2 if index<0 else a%2
        u=feature(z,t,g,via,index)[0]
        return ((root if index<0 else alt[index])(u)[:,0]>0).astype(int)
    return decide


def pooled(cost,den,actions):
    r=cost[:,np.arange(len(actions)),actions]
    return r.sum(1)/den.sum(0)


def study(data,m,t,scope,method):
    table=[]
    for k in d.PANELS:
        for g in GAPS:
            a=data[k,g]
            loss=a["loss"][:,m,t]
            den=a["den"]
            for route in ("time","space","direct"):
                orders=np.full(len(den),-1,int)
                begin=time.perf_counter()
                for history0,idx in history(data,k,g,scope):
                    x,y,f,w=merge(history0,m,t)
                    decide=learn(x,y,f,w,method,route)
                    ledger=Ledger(g,a["raw"][idx],a["ticks"][idx])
                    receipt=ledger.run(decide,"space"if route=="direct"else route)
                    assert (orders[idx]==-1).all()
                    orders[idx]=receipt.action
                assert (orders>=0).all()and(orders<4).all()
                elapsed=time.perf_counter()-begin
                risk=pooled(loss,den,orders)
                const=loss.sum(1)/den.sum(0)
                avg=const.mean(0)
                j=int(avg[:,0].argmin())
                freq=np.bincount(orders,minlength=4)/len(orders)
                null=avg.T@freq
                q=risk.mean(0)
                table.append(dict(panel=k,gap=g,scope=scope,reader=READERS[m],clock=CLOCKS[t],
                        policy=method,route=route,spatial=q[0],full=q[1],fixed=j,best=avg[j,0],
                        fixed_full=avg[j,1],balanced=null[0],balanced_full=null[1],uniform=avg[:,0].mean(),
                        oracle=loss[:,:,:,0].min(2).sum(1).mean()/den[:,0].sum(),seconds=elapsed,
                        **{s:v for s,v in zip(("tightMid","tightPast","wideMid","widePast"),freq)},
                        **{f"s{s}":v for s,v in zip(SEEDS,risk[:,0])}))
    return table


def run(root,cut,out,methods,names,ticks):
    data=make_data(root,cut)
    for m in names:
        for t in ticks:
            for method in methods:
                for scope in ("transfer","group"):
                    path=out/f"{READERS[m]}_{CLOCKS[t]}_{method}_{scope}.csv"
                    if path.exists():continue
                    result=study(data,m,t,scope,method)
                    print(path.name,round(sum(x["seconds"] for x in result),2),flush=True)
                    rows(path,result)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),sys.argv[4].split(","),[int(j)for j in sys.argv[5]],[int(i)for i in sys.argv[6]])
