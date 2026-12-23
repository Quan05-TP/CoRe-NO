"""Mask-blind training distribution and identical observations across readers."""
import math,sys,json,time
from pathlib import Path
import numpy as np
import torch
from . import stream as S
from .reader import Masked

SEEDS=(994471,995731,502529,343771,912466,170463,761017,851293)

def static(f):
    return np.isin(np.arange(S.N),S.IDS[f])

def masks(seed,n,kind="vary",patterns=None):
    if kind in S.PLANS:return np.broadcast_to(static(kind),(n,S.N)).copy()
    idx=np.arange(n)
    rng=np.random.default_rng(seed)
    if kind=="catalog":
        if patterns is None:raise ValueError("policy samples required")
        prior=patterns[rng.integers(0,len(patterns),n)]
    elif kind!="vary":raise KeyError(kind)
    # Pilot is mandatory. Precompute a dictionary of legal 59-point subsets.
    # Mix uniform samples, interpolated layouts and irregular station clusters.
    z=rng.gumbel(size=(n,S.N))
    where=np.array(S.GRID)
    _,site=np.unique(where[:,:2],axis=0,return_inverse=True)
    _,lag=np.unique(where[:,2],return_inverse=True)
    z[idx%8==2]+=rng.standard_normal(((idx%8==2).sum(),site.max()+1))[:,site]*2
    z[idx%8==3]+=rng.standard_normal(((idx%8==3).sum(),lag.max()+1))[:,lag]*2
    mix=idx%8>=4
    p=rng.uniform(size=(int(mix.sum()),1))
    z[mix]+=3.*(static(S.PLANS[0])*p+static(S.PLANS[1])*(1-p))
    z[:,:S.PILOT]=np.inf
    k=np.argpartition(z,-S.BUDGET,axis=1)[:,-S.BUDGET:]
    m=np.zeros_like(z,dtype=bool)
    m[idx[:,None],k]=True
    m[idx%8==0]=static(S.PLANS[0])
    m[idx%8==1]=static(S.PLANS[1])
    if kind=="catalog":m[idx%8>=4]=prior[idx%8>=4]
    if (m.sum(1)!=75).any()or not m[:,:S.PILOT].all():raise ValueError("budget")
    return m


def prepare(out,root):
    from ..h19 import local
    a,b=[local.mini(root,k,"cpu",replacement="pulse_regular") for k in S.PLANS]
    for part in ("fit","dev","cal","design"):
        w=[]
        for (x,y),(z,t) in zip(a[part],b[part]):
            if not torch.equal(y,t):raise ValueError("paired y")
            w.append(np.column_stack((S.combine(x.numpy(),z.numpy()),y.numpy())))
        sizes=np.array(list(map(len,w)))
        print(part,sizes.tolist(),sum(sizes),flush=True)
        np.savez(out/(part+".npz"),rows=np.vstack(w),sizes=sizes)
    np.savez(out/"historical.npz",**S.history(root))

def read(out,part,device):
    with np.load(out/(part+".npz"))as data:
        w=torch.as_tensor(data["rows"],device=device)
        sizes=data["sizes"]
    if len(sizes)!=12 or sizes.sum()!=len(w):raise ValueError("size")
    return w,sizes

def samples(sizes,batch,device):
    if batch%len(sizes):raise ValueError(batch)
    count=torch.as_tensor(sizes,device=device).repeat_interleave(batch//len(sizes))
    offsets=torch.as_tensor(np.cumsum(sizes)-sizes,device=device)
    return offsets.repeat_interleave(batch//len(sizes)), count

def sample(q,g):
    start,count=q
    return start+(torch.rand(len(start),generator=g,device=start.device)*count).long()

def risk(model,w,m):
    x,y=w[:,:S.N],w[:,S.N:]
    yhat=model(x,m)
    z=torch.where(m,x,0.)
    xm=z.sum(1)/S.BUDGET
    sd=(z.square().sum(1)/S.BUDGET-xm.square()).clamp_min(1.e-16).sqrt()
    mult=.25*sd+(y.square().mean(1)+1.e-16).sqrt()
    return ((y-yhat).square().mean(1)+1e-16).sqrt()/mult

def fit(out,seed,kind="direct",g=4,design="vary",updates=4096,bs=288,device="cuda",patterns=None,make=None,criterion=None,cap=None,start=None):
    torch.manual_seed(seed)
    t0=time.perf_counter() if start is None else start
    if cap is not None and cap<=0:raise ValueError("budget")
    gen=torch.Generator(device=device).manual_seed(seed+1)
    w,n=read(out,"fit",device)
    v,nv=read(out,"dev",device)
    m=torch.as_tensor(masks(seed,8192,design,patterns),device=device)
    train=samples(n,bs,device)
    valid=samples(nv,bs*6,device)
    dev_idx=sample(valid,gen)
    dev=v[dev_idx]
    dev_m=torch.as_tensor(masks(1992,len(dev),design,patterns),device=device)
    model=(Masked if make is None else make)(kind,g=g).to(device)
    objective=risk if criterion is None else criterion
    opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.001,
                          **({"fused":True}if device=="cuda"else {}))
    ids=sample(train,gen)
    mi=torch.randint(len(m),(bs,),generator=gen,device=device)
    def backward():
        args=(ids,) if getattr(objective,'uses_index',False) else ()
        loss=objective(model,w[ids],m[mi],*args).mean()
        loss.backward()
        return loss
    if device=="cuda":
        for i in range(3):
            opt.zero_grad(set_to_none=True)
            backward()
        opt.zero_grad(set_to_none=True)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            loss=backward()
    records=[]
    best=float('inf')
    progress=0.
    stop="updates"
    for step in range(1,updates+1):
        ids.copy_(sample(train,gen))
        mi.random_(len(m),generator=gen)
        if device=="cuda":graph.replay()
        else:
            opt.zero_grad(set_to_none=True)
            loss=backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
        if cap is None:progress=step/updates
        elif step==1 or step%16==0:
            if device=="cuda":torch.cuda.synchronize()
            progress=min(1.,(time.perf_counter()-t0)/cap)
        opt.param_groups[0]["lr"]=.00135*min(1.,step/64)*(.12+.88*math.cos(.5*math.pi*progress)**2)
        opt.step()
        if cap is not None and progress>=1.:
            stop="time"
            break
        if step==updates or step%512==0 or (cap is not None and step%128==0):
            with torch.no_grad():
                val=torch.cat([risk(model,x,q)for x,q in zip(dev.split(bs),dev_m.split(bs))]).mean().item()
                elapsed=time.perf_counter()-t0
                if cap is not None and elapsed>cap:
                    stop="time"
                    break
                records.append([step,val,loss.item(),elapsed])
                if val<best:
                    best=val
                    chosen={k:t.detach().clone()for k,t in model.state_dict().items()}
                    epoch=step
    if not np.isfinite(best):raise ValueError("non-finite checkpoint")
    model.load_state_dict(chosen)
    model.eval()
    if cap is not None and device=="cuda":torch.cuda.synchronize()
    return model,dict(seed=seed,design=design,kind=kind,g=g,n=sum(map(int,n)),steps=step,batch=bs,cap=cap,stop=stop,
                      selected=epoch,val=best,records=records,wall=time.perf_counter()-t0,
                      params=sum(p.numel()for p in model.parameters()))

@torch.no_grad()
def score(m,x,which,device="cuda"):
    x=torch.as_tensor(x,device=device,dtype=torch.float32)
    q=torch.as_tensor(which,device=device,dtype=torch.bool)
    if (q.sum(1)!=S.BUDGET).any()or not q[:,:S.PILOT].all():raise ValueError("budget")
    z=torch.where(q,x,torch.nan)
    return torch.cat([m(u,v)for u,v in zip(z.split(256),q.split(256))]).cpu().numpy()

def preview(out,updates,seed,kinds):
    from .dev import R
    history=np.load(out/"historical.npz")
    sizes=[0]+list(np.cumsum([len(history[k])for k in R]))
    h=np.vstack([history[k]for k in R])
    def rmse(y):
        errors=np.sqrt((y*y).mean(1))
        return np.asarray([errors[i:j].mean()for i,j in zip(sizes,sizes[1:])])
    x,y=h[:,:S.N],h[:,S.N:]
    base=rmse(y)
    rules={k:masks(seed,len(h),k)for k in S.PLANS}
    for path in sorted((out/"schedules").glob("*.npy")):
        rules[path.stem]=np.load(path)
    for label in kinds:
        k,g,d=label.split(".")
        torch.cuda.empty_cache()
        m,r=fit(out,seed,k,int(g),d,updates)
        r["results"]={}
        for rule,mask in rules.items():
            if d in S.PLANS and rule!=d:continue
            a=score(m,x,mask)
            r["results"][rule]=(100*(1-rmse(y-a)/base)).round(3).tolist()
        print(json.dumps(r),flush=True)
        del m

if __name__=="__main__":
    out=Path(sys.argv[1])
    if sys.argv[2]=="prepare":prepare(out,Path(sys.argv[3]))
    else:
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            preview(out,int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
