"""Geometry, token reliability and conditional resolution as diagnostics. Validation only."""
from pathlib import Path
import math,sys,numpy as np,torch
from torch.nn import functional as F
from . import trial417 as dev,novel416 as nn,data413 as d
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
ROOT="rank420a"
LOCK="327baeb9eaff919e2fa5d302554edc4def886fe79e963cd3621f3498292beec7"
def restore(home,i):
    src=home/dev.ROOT/"sealed.json"
    assert ar.stamp(src)==LOCK
    r=ar.get(src)["records"][i]
    f=src.parent/f"weights{i}.npz"
    assert ar.stamp(f)==r["sha"]
    model=dev.build(r["method"],0)
    with np.load(f,allow_pickle=False)as z:model.load_state_dict({k:torch.tensor(z[k])for k in z.files})
    model.eval()
    return model
@torch.no_grad()
def score(model,x,p,m):
    # Recover resolution features by listening at the input to the spatial prior.
    store=[]
    hook=model.smooth.register_forward_pre_hook(lambda mod,args:store.append(args[0][:,:,-32:]))
    try:out=model(x,p,m)
    finally:hook.remove()
    stat=store[0].view(len(x),10,10,4,8)
    dist=(model.query[:,None]-p[:,:,None,:2]).square().sum(-1)
    min_dist=dist.masked_fill(~m[:,:,None],1.e6).amin(1).reshape(-1,10,10)
    density=(torch.exp(-25.*dist)*m[:,:,None]).sum(1).reshape(-1,10,10)
    # Spatial risks known at inference, signs fixed a priori.
    cov=stat.mean(-1)
    risk=torch.stack([min_dist,-density,-cov[...,1],-cov[...,2],cov[...,3],-cov[...,0],
                      -m.sum(1).float()[:,None,None].expand_as(density)],-1)
    return out,risk
NAMES=("distance","density","local","resolved","gap","intensity","tokens")
def regions(f):
    return F.adaptive_avg_pool2d(f[:,None],10)[:,0]
def select(p,m):
    # Matched count. A restricted view from the left and a random subset of the same size.
    left=m&(p[...,0]<=0.)
    empty=~left.any(1)
    ids=p[...,0].masked_fill(~m,100.).argmin(1)
    left=left|(F.one_hot(ids,num_classes=m.shape[1]).bool()&empty[:,None])
    order=torch.rand(m.shape,generator=torch.Generator(device=p.device).manual_seed(621),device=p.device)
    order=order.masked_fill(~m,2.).argsort(1).argsort(1)
    random=(order<left.sum(1,keepdim=True))
    assert random.sum()==left.sum()
    return left,random
@torch.no_grad()
def fit(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=True
    model=restore(home,i)
    x,p,m,y=d.batch(d.load(home,"val"))
    t=tick()
    data={}
    for tag,valid in zip(("official","left","random"),(m,*select(p,m))):
        rows=[]
        for j in range(0,len(x),64):
            a,b,c,v=[z[j:j+64]for z in (x,p,valid,y)]
            z,r=score(model,a*c[...,None],b*c[...,None],c)
            err=(v-z).square().mean((-2,-1))
            out=regions(err)
            row=torch.cat([out[...,None],r],-1)
            rows.append(row.flatten(1,2))
        data[tag]=torch.cat(rows).cpu().numpy()
        print(i,tag,round(float(np.sqrt(data[tag][:,:,0].mean())),6),round(tick()-t,2),flush=True)
    h=save(root/f"risk{i}.npz",**data)
    ar.put(root/f"r{i}.json",dict(key=model.key,sha=h))
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[];layout=[]
    for i in range(8):
        info=ar.get(root/f"r{i}.json")
        f=root/f"risk{i}.npz"
        assert info["sha"]==ar.stamp(f)
        with np.load(f,allow_pickle=False)as z:
            for tag in z.files:
                a=z[tag].astype(float)
                e=a[:,:,0]
                # Columns run along the x coordinate. Avoid the center two bins in split diagnostics.
                grid=e.reshape(-1,10,10)
                v=dict(method=info["key"],layout=tag,all=np.sqrt(e.mean()),near=np.sqrt(grid[:,:,:4].mean()),far=np.sqrt(grid[:,:,6:].mean()))
                layout.append(v)
                for k,name in enumerate(NAMES):
                    r=a[:,:,k+1]
                    order=np.argsort(r.ravel(),kind="stable")
                    total=e.size
                    rmse=lambda x:np.sqrt(x.mean())
                    lo=rmse(e.ravel()[order[:total//4]])
                    hi=rmse(e.ravel()[order[-total//4:]])
                    keep=rmse(e.ravel()[order[:total//2]])
                    # Within-object dependence removes the direct effect of scan count.
                    cov=lambda x:x-x.mean(1,keepdims=True)
                    u=cov(e);v0=cov(r)
                    num=(u*v0).sum(1);den=np.sqrt((u*u).sum(1)*(v0*v0).sum(1))
                    corr=np.divide(num,den,out=np.zeros_like(num),where=den>1e-10)
                    rows.append(dict(method=info["key"],layout=tag,risk=name,low=lo,high=hi,keep=keep,within=corr.mean()))
                    if tag=="left"and k==3:print(info["key"],round(lo,5),round(hi,5),round(corr.mean(),4))
    table(root/"scope.csv",layout)
    table(root/"risk.csv",rows)
    files=["scope.csv","risk.csv"]
    ar.put(root/"sealed.json",dict(predictions=LOCK,hashes={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack420_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:fit(root,home,int(job))
