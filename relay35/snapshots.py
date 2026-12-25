"""Historical replay of finite norm-loss decisions on H34 trajectories."""
import time
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
from relay34 import study as Z
from aperture32 import gaussian as G
from . import source as S,guard,curves

REPLAY=("Direct","H31LiftNative","Native","Regress","H31SymWide","Transport33","Joint","H31March")


def pool(args):
    n,i,x,y,_=S.select(S.lists(args,"Cal"),384)
    m,j,u,v,_=S.select(S.lists(args,"Check"),256)
    t,h,a,b,_=S.select(list(S.released(args[2])),1000)
    assert n==m and len(n)==32
    k=np.r_[i,j+32,h+64]
    return dict(x=np.vstack((x,u,a)),y=np.vstack((y,v,b))[:,S.D.I.CORE],i=k,names=n+m+t)


def cache(args,dest):
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        data=pool(args)
        p=dest/'pool.npz'
        if p.exists():
            with np.load(p)as z:
                for k,v in data.items():assert np.array_equal(z[k],v)
        else:np.savez(p,**data)
        x=data["x"]
        for k in REPLAY:
            p=dest/(k+'.npz')
            if p.exists():continue
            model=Z.restore(k)
            states=torch.load(args[1]/'series'/(k+'_344047.pt'),map_location='cpu',weights_only=True)['states']
            out={}
            for name in ('step8192','fixed'):
                model.load_state_dict(states[name],strict=True)
                for v,s,key in [(x,1.,'raw'),(*guard.units(x),'unit')]:
                    out[key+name]=Z.read(model,v,256,"cpu")[:,S.D.I.CORE]*s
            np.savez(p,**out)


def reliability(y,p,pred,ref):
    win=G.rms(y-p)<G.rms(y)
    auc=.5 if np.unique(win).size<2 else roc_auc_score(win,pred)
    order=np.argsort(-pred,kind="stable")
    keep=order[:len(order)//2]
    base=G.rms(y)
    score=1.-G.rms(y[keep]-p[keep]).mean()/base[keep].mean()
    return dict(n=len(y),auc=auc,brier=np.mean((win-pred)**2),fraction=win.mean(),
                nullBrier=np.mean((win-ref)**2),mean=pred.mean(),topHalf=score*100.)


def replay(args,dest,output):
    cache(args,dest)
    with np.load(dest/'pool.npz')as w:
        names,i,x,y=(w[k]for k in ("names","i","x","y"))
    y=y.astype(float)
    s=i<32
    rows=[]
    witness=[]
    with threadpool_limits(1):
        for k in REPLAY:
            with np.load(dest/(k+'.npz'))as d:
                for u in ("raw","unit"):
                    a,b=[d[u+m].astype(float)for m in ('step8192','fixed')]
                    if u=="unit" and np.max(np.abs(d["rawfixed"]-b))<2.e-5:continue
                    t=time.monotonic()
                    model,base=curves.train(x[s],y[s],a[s],b[s])
                    sec=time.monotonic()-t
                    p,c=curves.forecast(model,base,x,a,b)
                    path=dest/("v"+u+k+".npz")
                    if path.exists():
                        with np.load(path)as old:
                            np.testing.assert_allclose(old["p"],p)
                            np.testing.assert_allclose(old["c"],c)
                    for j in range(32,len(names)):
                        h=i==j
                        info=dict(model=k,units=u,split="Check"if j<64 else "Historical",panel=names[j])
                        for arm,v in [("early",a),("late",b),("average",.5*(a+b)),("choice",p)]:
                            rows.append(dict(**info,arm=arm,**G.stats(y[h],v[h])))
                        for arm,v,l,m in [("choice",p,1,2),("late",b,6,7)]:
                            witness.append(dict(**info,arm=arm,fit=sec,
                                **reliability(y[h],v[h],c[h,l],c[h,m])))
                    print("replay",k,u,round(sec,2),flush=True)
    G.save(output/"selection.csv",rows)
    G.save(output/"reliability.csv",witness)
