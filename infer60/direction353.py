"""Debias the regularized inverse in its jointly identifiable directions."""
from pathlib import Path
import sys,time,math
import numpy as np
import torch
from torch import nn
from .registry import ar,table,save
from .report69 import archive
from .linear348 import load,resize,right,expand,reduce
from .mesh303 import tick
from .modes352 import ROOT as CACHE
from .net351 import pack,unpack,Local,UNet,FNO,settings,opt,metrics,objective
ROOT="direction353a"
KINDS=("Free","Range","Split","Coarse","Soft","Joint","UNet","FNO")
SEAL="a7e37245ae574541017f939859d1def37f0150d88fc5621bb3222b475341ec6f"
def read(home):
    root=home/CACHE
    assert ar.stamp(root/"sealed.json")==SEAL
    allfiles=ar.get(root/"sealed.json")["shards"]
    def dataset(m,s):
        y=load(home,m,s,"y")
        folds=[]
        for record in sorted(allfiles,key=lambda r:r["fold"]):
            j=record["fold"]
            if record["m"]!=m or (j==4)!=(s=="dev"):continue
            p=root/record["path"]
            assert ar.stamp(p)==record["sha"]
            with np.load(p,allow_pickle=False)as z:
                v,h,u,g,r=[torch.from_numpy(z[k]).cuda()for k in ("f","diag","u","bank","rhs")]
            sel=slice(None)if j==4 else slice(2250*j,2250*(j+1))
            folds.append((v,h,u,g,r,y[sel]))
        return folds
    return [[q for i in range(3)for q in dataset(i,s)]for s in ("train","dev")]
def subset(data,ix):
    v,h,u,g,r,y=data
    return v[ix].float(),h,u[ix],g,r[ix],y[ix]

class Model(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.kind=k
        c=22
        self.net=UNet(c)if k=="UNet"else FNO(c)if k=="FNO"else Local(c)
        r=resize()
        self.register_buffer("R",r.float())
        self.register_buffer("D",right(r).float())
        t=torch.linspace(-1.,1.,64,device="cuda")
        self.register_buffer("grid",torch.stack(torch.meshgrid(t,t,indexing="ij"))[None])
    def forward(self,v,h,u,g,b):
        n=len(v)
        inp=torch.cat([pack(v),h.view(1,1,64,64).expand(n,1,64,64),u.view(n,1,64,64),
                    self.grid.expand(n,2,64,64),b.reshape(n,2,64,64)*30],1)
        d=unpack(self.net(inp))*.15
        z=reduce(d,self.R)
        k=self.kind
        if k=="Range":corr=-z
        elif k=="Split":corr=-z*(1-h.reshape(1,-1).clamp(0,1))
        elif k=="Soft":corr=b[:,1]-z@g[1]
        elif k=="Coarse":corr=b[:,0]-z@g[0]
        elif k=="Joint":corr=-z@g[0]
        else:return v[:,0].flatten(1)+d
        return v[:,0].flatten(1)+d+expand(corr,self.D)

@torch.no_grad()
def estimate(net,d):
    ps=[]
    for ix in torch.arange(len(d[0]),device="cuda").split(64):
        ps.append(net(*subset(d,ix)[:-1]).clamp(0,1))
    return torch.cat(ps)

def update(net,op,data,ids):
    *inp,y=subset(data,ids)
    op.zero_grad(set_to_none=True)
    pred=net(*inp)
    loss=objective(pred,y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
    op.step()
    return loss
def order(seed,n,batch=24):
    gen=torch.Generator().manual_seed(seed)
    f=torch.randint(12,(n,),generator=gen)
    x=torch.randint(2250,(n,batch),generator=gen)
    h=ar.sha(f.numpy().tobytes()+x.numpy().tobytes())
    return f.tolist(),x.cuda(),h
def pilot(root,home,i):
    settings()
    torch.manual_seed(4096)
    k=KINDS[i]
    tr,dev=read(home)
    net=Model(k).cuda()
    op=opt(net,.0015)
    folds,indices,h=order(7618,1536)
    p=sum(v.numel()for v in net.parameters())
    print("init",i,k,p,tick(),flush=True)
    rows=[]
    sec=0.
    for j in range(6):
        if j==4:op.param_groups[0]["lr"]*=.25
        t=tick()
        for pos in range(j*256,(j+1)*256):
            loss=update(net,op,tr[folds[pos]],indices[pos])
        sec+=tick()-t
        for m,d in enumerate(dev):
            a,b=metrics(estimate(net,d),d[-1])
            assert math.isfinite(a)
            rows.append(dict(kind=k,params=p,m=m,step=(j+1)*256,seconds=sec,mean=a,ratio=b,order=h))
        print("dev",k,(j+1)*256,round(sec,2),*(round(r["mean"],5)for r in rows[-3:]),flush=True)
    ar.put(root/f"part{i}.json",dict(rows=rows))
    print("end",i,flush=True)
def summary(root,home):
    rows=[r for i in range(8)for r in ar.get(root/f"part{i}.json")["rows"]]
    assert len({r["order"] for r in rows})==1
    table(root/"curves.csv",rows)
    for k in KINDS:print(k,*[round(r["mean"],5)for r in rows if r["kind"]==k and r["step"]==1536])
    archive(home,root,["curves.csv"],"pack353_")

if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:pilot(root,home,int(job))
