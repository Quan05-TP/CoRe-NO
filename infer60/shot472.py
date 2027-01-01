"""Official SNIST fits. Full input and same profile/noise draws for all arms within a seed."""
from pathlib import Path
import sys,time,math,numpy as np,torch
from torch import nn
from . import echo467 as e,phase470 as p,hybrid471 as h,steer469 as s
from .registry import ar,save,table
from .mesh303 import tick
from .report69 import archive
ROOT="shot472a"
SEEDS=(12143,73181,102241)
BUDGETS=("steps","clock")
STEPS=3200
WALL=35.
BATCH=48
# 3 rounds of 4 methods on one host per seed and budget.
METHODS=("gap","band","scramble","speed","resnet","wiener","joint","nodrift","steer","gather","mlp","reference")
PRIMARY=METHODS[0]
ANALYTIC=("prior","ridge","rbf","spatial_ridge","spatial_rbf")
PROBES=("full","gain","phase","near","far","low")
def jobs(i):
    for j,seed in enumerate(SEEDS):
        mode=BUDGETS[(i//4+j)%2]
        for r in range(len(METHODS)//4):
            a=(r+j)%3
            yield METHODS[4*a+(i%4+j+a)%4],seed,mode
def label(key,seed,b):return f"{key}_{seed}_{b}"
class Companion(nn.Module):
    def __init__(self,x,key):
        super().__init__()
        self.key=key
        self.register_buffer("prior",h.spectrum(x))
        self.base=p.Phase("gap").base
    def forward(self,x):
        if self.key=="wiener":y=h.filter_trace(x,self.prior)
        else:
            d=torch.fft.fft(x,dim=1)
            f=torch.fft.fftfreq(271,device=x.device)
            y=torch.fft.ifft(d*((f.abs()>.043)&(f.abs()<.181))[:,None],dim=1).real
        z=e.analytic(y)
        u,v=y,z.imag
        a=[x,y,v,z.abs().log1p()]
        if self.key=="scramble":
            perm=torch.tensor([2,15,6,18,9,1,11,0,13,3,17,10,5,19,8,14,4,16,7,12],device=x.device)
            w=u[:, :,perm];r=v[:, :,perm]
            a.extend([*p.rel(w,r,1),*p.rel(w,r,2)])
        elif self.key=="wiener":a.extend([*p.rel(u,v,1),*p.rel(u,v,2)])
        else:a=a*2
        return self.base(torch.stack(a,1))
def build(x,y,k,seed):
    if k in ("wiener","band","scramble"):
        torch.manual_seed(seed)
        m=e.Model(x,y,"resnet")
        m.net=Companion(x,k)
        m.key=k
        return m.to(x.device)
    if k in p.NAMES:return p.build(x,y,k,seed)
    if k in h.NAMES:return h.build(x,y,k,seed)
    if k in s.NAMES:return s.build(x,y,k,seed)
    return e.build(x,y,k,seed)
def inputs(home,fetch=False):
    tags=list(e.db.CATALOG)[2:5]
    data=[e.db.read(home,k,fetch)for k in tags]
    hold=torch.as_tensor(np.concatenate(data),device="cuda"if torch.cuda.is_available()else "cpu")
    keys={k:ar.stamp(home/e.db.ROOT/(k+".npy"))for k in tags}
    return hold,keys
def transform(x,key):
    if key=="full":return x
    if key=="gain":
        u=torch.linspace(-.4,.4,20,device=x.device).exp()
        return x*u
    if key=="phase":
        u=torch.linspace(0.,1.,20,device=x.device)
        theta=(torch.arange(20,device=x.device)*7%20-9.5)*math.pi/10
        return (e.analytic(x)*torch.polar(torch.ones_like(u),theta)).real
    if key=="near":return x*(torch.arange(20,device=x.device)<10)
    if key=="far":return x*(torch.arange(20,device=x.device)>=10)
    if key=="low":
        f=torch.fft.fftfreq(271,device=x.device)
        return torch.fft.ifft(torch.fft.fft(x,dim=1)*(f.abs()<.128)[:,None],dim=1).real
    raise ValueError(key)
def kernels(x,y,t):
    # Select hyperparameters on internal split with synthetic noise, then refit.
    def representation(a,n):return a if n==0 else torch.fft.fft(a,dim=-1,norm="ortho").abs()
    def make(a,b):
        a=a.flatten(1).double();b=b.flatten(1).double()
        scale=a.square().sum(1).mean().clamp_min(1.e-10).sqrt()
        a,b=a/scale,b/scale
        yield 0,a@a.T,b@a.T
        d1=torch.cdist(a,a).square()
        d2=torch.cdist(b,a).square()
        for u in (.02,.125,.5,1.,2.):yield u,(-u*d1).exp(),(-u*d2).exp()
    def fit(A,B,y,v):
        I=torch.eye(len(y),device=y.device,dtype=A.dtype)
        return ((B@torch.linalg.solve(A+v*I,(y-y.mean(0)).double()))+y.mean(0)).float().clamp(0.,4000.)
    keep=torch.arange(len(y),device=x.device)%6!=5
    train,val=x[keep],x[~keep]
    eps=torch.randn(val.shape,device=x.device,generator=torch.Generator(device=x.device).manual_seed(98731))
    noisy=torch.cat([val+i*train.std()*eps for i in (0,1,2)])
    out=[y.mean(0).expand(len(t),-1)]
    meta={}
    for n in (0,1):
        best={}
        for u,A,B in make(representation(train,n),representation(noisy,n)):
            for reg in (.0001,.001,.01,.1,1.,10.,100.):
                score=(fit(A,B,y[keep],reg)-y[~keep].repeat(3,1)).square().mean().item()
                best[u!=0]=min(best.get(u!=0,(1.e14,)),(score,u,reg))
        for r in (False,True):
            mse,v,reg=best[r]
            for u,A,B in make(representation(x,n),representation(t,n)):
                if u==v:
                    meta[ANALYTIC[len(out)]]=dict(gamma=u,ridge=reg,validation=float(mse**.5))
                    out.append(fit(A,B,y,reg));break
    assert len(out)==len(ANALYTIC)
    return torch.stack(out),meta
def fit(root,i,k,seed,mode,x,y,hold):
    name=label(k,seed,mode)
    if (root/(name+".json")).exists():return record(root,i,k,seed,mode)
    start=tick()
    net=build(x,y,k,seed)
    setup=tick()-start
    info=e.train(net,x,y,seed,STEPS if mode=="steps"else 0,WALL if mode=="clock"else 0.,BATCH)
    t=tick()
    pred=e.estimate(net,hold)
    sec=tick()-t
    vals=[pred]
    if k in (PRIMARY,"resnet","band","wiener"):
        for probe in PROBES[1:]:vals.append(e.estimate(net,transform(hold,probe)))
    assert torch.isfinite(torch.stack(vals)).all()
    weights=save(root/(name+"_net.npz"),**{key:a.detach().cpu().numpy()for key,a in net.state_dict().items()})
    sha=save(root/(name+".npz"),pred=torch.stack(vals).cpu().numpy())
    ar.put(root/(name+".json"),dict(method=k,seed=seed,budget=mode,slot=i,sha=sha,weights=weights,
          setup=setup,inference=sec,probes=len(vals),**info))
    print("saved",i,name,info["steps"],round(info["elapsed"],3),flush=True)
def record(root,i,k,seed,mode):
    name=label(k,seed,mode)
    q=ar.get(root/(name+".json"))
    assert (q["method"],q["seed"],q["budget"],q["slot"])==(k,seed,mode,i)
    assert (q["steps"]==STEPS if mode=="steps"else q["elapsed"]>=WALL)
    assert ar.stamp(root/(name+"_net.npz"))==q["weights"]
    assert ar.stamp(root/(name+".npz"))==q["sha"]
    return q
def prepare(root,home):
    t=time.perf_counter()
    x,y=(torch.as_tensor(e.db.read(home,k))for k in list(e.db.CATALOG)[:2])
    hold,src=inputs(home,True)
    start=time.perf_counter()
    data,meta=kernels(x,y,hold.cpu())
    sha=save(root/"kernels.npz",pred=data.numpy())
    ar.put(root/"inputs.json",dict(source=src,sha=sha,parameters=meta,seconds=time.perf_counter()-start))
    print("prepared",list(meta),round(time.perf_counter()-t,2),flush=True)
def run(root,home,i):
    e.configure()
    start=tick()
    x,y,_,_=e.trainset(home,False)
    hold,src=inputs(home)
    assert ar.get(root/"inputs.json")["source"]==src
    for job in jobs(i):fit(root,i,*job,x,y,hold)
    print("end",i,round(tick()-start,2),flush=True)
def summary(root,home):
    rows=[record(root,i,*j)for i in range(8)for j in jobs(i)]
    assert len(rows)==len(set((r["method"],r["seed"],r["budget"])for r in rows))==len(METHODS)*6
    assert len(set(r["sha"]for r in rows))==len(rows)
    for b in BUDGETS:
        for seed in SEEDS:
            assert len(set(r["slot"]//4 for r in rows if r["seed"]==seed and r["budget"]==b))==1
    table(root/"timing.csv",rows)
    obj=ar.get(root/"inputs.json")
    assert ar.stamp(root/"kernels.npz")==obj["sha"]
    ar.put(root/"sealed.json",dict(source=e.LOCK,inputs=obj,primary=PRIMARY,records=rows,
        controls=ANALYTIC,probes=PROBES))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["timing.csv","sealed.json"],"pack472_")
def proof():
    torch.set_num_threads(1)
    x=torch.randn(60,271,20);y=torch.randn(60,9)*300+2000
    for k in METHODS:
        m=build(x,y,k,334)
        loss=(m(x[:6])-y[:6]).square().mean()
        loss.backward()
        assert all(t.grad is None or torch.isfinite(t.grad).all()for t in m.parameters())
        m.eval()
        a=e.estimate(m,x[:4]);b=e.estimate(m,x[1:2])
        assert (a[1]-b[0]).abs().max()<.02
        print(k,sum(p.numel()for p in m.parameters()),round(float(loss)**.5,2))
    assert kernels(x,y,x[:7])[0].shape==(len(ANALYTIC),7,9)
    assert len(set(job for i in range(8)for job in jobs(i)))==len(METHODS)*6
    for k in PROBES:assert transform(x,k).shape==x.shape
    print("synthetic checks passed")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    elif job=="proof":proof()
    elif job=="prepare":prepare(root,home)
    else:run(root,home,int(job))
