"""CPU development, with no held panels or CUDA resources."""
from pathlib import Path
import sys,time,json
import numpy as np
import torch
from . import bank as B,blocks,exchange as X
from ..h15.source import norm,rms
from ..h15 import operator

KINDS=("strata","bumps","bumpforce","slab")
def read(root,name,key,mode,n=None):
    paths=blocks.access(root,name,key)[:n]
    if not paths or n is not None and len(paths)!=n:raise ValueError((name,key,len(paths)))
    nobs=sum(j.stat().st_size for j in paths)
    xys=[]
    plan=B.geometry(mode)[1]
    for path in paths:
        d=blocks.load(path)
        xys.append(np.column_stack((d["x"][:,plan],d["x"][:,124:],d["d"])))
    a=torch.from_numpy(np.vstack(xys))
    if not torch.equal(a[:,75:91],a[:,91+B.CENTER]):raise ValueError("identity")
    return a[:,:75].contiguous(),a[:,75:].contiguous()

def bundle(row):
    x,y=row
    z,s=norm(x)
    t=s/(s.view(-1,4).mean(1,keepdim=True).repeat_interleave(4,0))
    return torch.cat([z,y/s,t],1)

def compose(data):
    w=[bundle(r)for r in data]
    start=np.cumsum([0]+list(map(len,w)))[:-1]
    size=[len(x)//4 for x in w]
    return torch.cat(w),size,start

def sample(size,start,m,generator):
    if m%4:raise ValueError("batch")
    ix=[s+4*torch.randint(n,(m//4,1),generator=generator)for s,n in zip(start,size)]
    return (torch.cat(ix)+torch.arange(4)[None]).flatten()

def build(fit,mode,tag,h,k,depth):
    pairs=[(x,y[:,:16])for x,y in fit]
    from . import projected
    from . import movement,schur,beacon,sector
    if tag in sector.RULES:return sector.Model(mode,pairs,tag,h,k,depth)
    if tag in beacon.RULES:return beacon.Model(mode,pairs,tag,h,k,depth)
    if tag in schur.OPTIONS:return schur.Resolve(mode,pairs,tag,h,k,depth)
    if tag in movement.OPTIONS:return movement.Movement(mode,pairs,tag,h,k,depth)
    if tag in projected.OPTIONS:return projected.Project(mode,pairs,tag,h,k,depth)
    if tag=="Flow":
        return X.ascent.Flow(B.geometry(mode)[0],pairs,8 if mode=="Twelve"else 4,"Free",h,k)
    if tag=="Arrival":
        from ..h19 import arrival,geometry
        return arrival.Arrival(mode,"Fixed",dict(fit=pairs),h,k)
    return X.Exchange(mode,pairs,tag,h,k,depth)

def objective(m,z,y,weight):
    from . import projected
    from . import movement,schur,beacon,sector
    if isinstance(m,sector.Model):return sector.objective(m,z,y,len(z),weight)
    if isinstance(m,beacon.Model):return beacon.objective(m,z,y,len(z),weight)
    if isinstance(m,schur.Resolve):return schur.objective(m,z,y,len(z),weight)
    if isinstance(m,movement.Movement):return movement.objective(m,z,y,len(z),weight)
    if isinstance(m,projected.Project):return projected.objective(m,z,y,len(z),weight)
    if isinstance(m,X.Exchange):return X.risk(m,z,y,len(z),weight)
    v,_,f=m.decode(*m.encode(z),len(z))
    target=y[:,16:516].reshape(-1,5,100)
    p=f.view_as(target)
    loss=operator.objective
    return (loss(v,y[:,:16])+.29*loss(p,target)+.0725*loss(p[:,2:]-p[:,1:-1],target[:,2:]-target[:,1:-1]))

@torch.no_grad()
def error(model,row,cross=False):
    x,y=row
    z,s=norm(x)
    def forward(u):
        if cross:
            v=model.fields(u,len(u))
            return v[len(u):,model.central]
        return model(u)
    pred=torch.cat([forward(q)for q in z.split(128)])
    if cross:
        if model.variant=="Reversed":s=X.medium(s)
        elif model.variant=="Sham":s=X.source(s).view(-1,128,1).roll(4,1).flatten(0,1)
        elif model.variant!="NoSwap":s=X.source(s)
    return 100.*(1.-float(rms(pred*s-y[:,:16]).mean()/rms(y[:,:16]).mean()))

def fit_one(fit,dev,hist,mode,tag,seed,steps=2048,b=96,h=96,k=16,depth=3,weight=.36,verbose=False):
    torch.manual_seed(seed)
    t=time.perf_counter()
    m=build(fit,mode,tag,h,k,depth)
    opt=torch.optim.AdamW(m.parameters(),lr=.00165,weight_decay=.001)
    gen=torch.Generator().manual_seed(seed+434)
    samplebank,size,start=compose(fit)
    curve=[]
    best=-np.inf
    saved=None
    for i in range(1,steps+1):
        ids=sample(size,start,b//len(fit),gen)
        q=samplebank.index_select(0,ids)
        opt.zero_grad(set_to_none=True)
        loss=objective(m,q[:,:75],q[:,75:],weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        for group in opt.param_groups:group["lr"]=.00021+.00144*(.5+.5*np.cos(np.pi*i/steps))
        opt.step()
        if i==steps or i%256==0 or i==64:
            m.eval()
            gain=[error(m,row)for row in dev]
            if not np.isfinite(gain).all():raise ValueError("nonfinite")
            if np.mean(gain)>best:
                saved={n:v.detach().clone()for n,v in m.state_dict().items()}
                best=np.mean(gain)
                chosen=i
            curve.append([i,round(time.perf_counter()-t,2),gain])
            if verbose:print(tag,i,curve[-1][1],np.round(gain,2),flush=True)
            m.train()
    m.load_state_dict(saved)
    m.eval()
    pred={n:error(m,row)for n,row in hist.items()}
    cross=[error(m,w,True)for w in dev]if isinstance(m,X.Exchange)else []
    return dict(method=tag,curve=curve,choice=chosen,seed=seed,dev=best,score=pred,cross=cross,
                trainable=sum(p.numel()for p in m.parameters()),duration=time.perf_counter()-t)

def history(root,mode):
    parts={}
    for name,a in B.dev(root).items():
        x=torch.from_numpy(B.select(a,mode)).float()
        parts[name]=(x[:,:75],x[:,75:])
    return parts

def run(path,root,out,mode,n,limit,steps,tags,seeds,b=96,h=96,k=16,depth=3):
    tasks=KINDS[:n]
    train=[read(path,name,"fit",mode,count)for name,count in zip(tasks,limit)]
    dev=[read(path,name,"dev",mode)for name in tasks]
    hist=history(root,mode)
    with out.open("x",encoding="utf8")as o:
        for j,seed in enumerate(seeds):
            for tag in tags[::(-1)**j]:
                rec=fit_one(train,dev,hist,mode,tag,seed,steps,b,h,k,depth,verbose=True)
                print(tag,seed,rec["choice"],round(float(rec["dev"]),2),
                      np.round(list(rec["score"].values()),2),np.round(rec["cross"],2),flush=True)
                o.write(json.dumps(rec,allow_nan=False)+"\n")
                o.flush()

if __name__=="__main__":
    torch.set_num_threads(1)
    nums=lambda s:list(map(int,s.split(",")))
    z=sys.argv
    run(*map(Path,z[1:4]),z[4],int(z[5]),nums(z[6]),int(z[7]),z[8].split(","),nums(z[9]),*map(int,z[10:]))
