"""Conditional acquisition values. All fitting uses H458 train rows only."""
import math,sys,time,numpy as np,torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from .registry import ar,save,table
from .report69 import archive
from .mesh303 import tick
from . import layout458 as d
ROOT="choose459a"
METHODS=("coupled","empirical","direct","sensitivity")
SEEDS=(1879,4637,16699)
BUDGETS=("steps","clock")
STEPS=1800
WALL=22.
BATCH=48
def jobs(i):
    for j,s in enumerate(SEEDS):
        yield METHODS[(i+j)%4],s,BUDGETS[(i//4+j)%2]
def name(k,s,b):return f"{k}_{s}_{b}"
def regions(device):
    u=torch.ones(2,16,16,device=device)
    u[1]=0.;u[1,4:12,4:12]=1.
    return u.flatten(1)
def read(home):
    root=home/d.ROOT
    src=ar.get(root/"sealed.json")
    assert src["layouts"]==[list(p)for p in d.layouts()] and src["pilot"]==list(d.P)
    assert ar.stamp(home/d.it.a.ROOT/"sealed.json")==src["operator"]
    pilots=torch.empty(d.N+d.V,6,128,128,device="cuda")
    bank={k:[None]*d.K for k in ("loss","basis","spread","errors")}
    for i,r in enumerate(src["records"]):
        file=root/f"part{i}.npz"
        assert ar.stamp(file)==r["sha"]
        with np.load(file,allow_pickle=False)as z:
            pilots[i::8]=torch.from_numpy(z["pilot"]).cuda()
            for k in bank:
                x=torch.from_numpy(z[k]).cuda()
                bank[k][i],bank[k][i+8]=x.unbind()
    return pilots,{k:torch.stack(v)for k,v in bank.items()}
def norm(x,axis=0):
    return ((x-x.mean(axis,keepdim=True))/x.std(axis,keepdim=True).clamp_min(1.e-8)).clamp(-6.,6.)
def demean(x,dim):return x-x.mean(dim,keepdim=True)
def features(raw):
    # No target-derived feature from outside the training part of the table.
    u=raw["basis"]
    e=raw["errors"][:,:d.N]
    levels=u[...,:1]
    emp=e.mean(1)[...,None]
    arm=norm(torch.eye(16,device=e.device))[:,None,:].expand(-1,256,-1)
    gh=norm(emp,axis=(0,1))
    common=torch.cat([norm(emp),gh,arm],2)
    # Dimension matched. The empirical control is given a per-patch training error signature.
    geo=torch.cat([norm(u),norm(u,axis=(0,1))],2)
    amp=torch.cat([norm(levels),norm(levels,axis=(0,1))],2)
    loc=amp.repeat(1,1,10)
    return dict(coupled=torch.cat([common,geo],2),empirical=torch.cat([common,torch.zeros_like(geo)],2),
        sensitivity=torch.cat([common,loc],2),direct=torch.cat([common,geo],2))
def patchloss(raw):
    e=raw["errors"][:,:d.N].permute(1,2,0)
    score=raw["loss"][:,:d.N].permute(1,2,0)
    e=demean(e,-1)/e.mean((1,2),keepdim=True).clamp_min(1.e-7)
    score=demean(score,-1)
    return e,score
def layer(i,o,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride,1),nn.GroupNorm(8,o),nn.SiLU())
class Value(nn.Module):
    def __init__(self,key,rows,stat,local,delta):
        super().__init__()
        u=rows[:d.N]
        self.register_buffer("mu",u.mean((0,2,3),keepdim=True))
        self.register_buffer("scale",u.std((0,2,3),keepdim=True).clamp_min(1.e-8))
        self.register_buffer("stat",stat)
        D=torch.linspace(-1.,1.,16,device=u.device)
        a,b=torch.meshgrid(D,D,indexing="ij")
        self.register_buffer("pos",torch.stack([a,b,a*a,b*b,a*b,regions(u.device)[1].reshape(16,16)],0)[None])
        self.register_buffer("mu_local",local.mean(0))
        self.register_buffer("mu_delta",delta.mean(0))
        self.register_buffer("sigma",demean(delta,0).square().mean((0,2)).sqrt().clamp_min(.0001))
        self.register_buffer("region",regions(u.device))
        self.key=key
        self.encode=nn.Sequential(layer(6,24,2),layer(24,32),layer(32,48,2),layer(48,48),layer(48,64,2))
        self.back=nn.Sequential(layer(70,64),layer(64,64),layer(64,64))
        self.signal=nn.Conv2d(64,32,1)
        self.head=nn.Sequential(nn.Linear(stat.shape[-1],64),nn.SiLU(),nn.Linear(64,32))
        self.direct=nn.Sequential(nn.Conv2d(64,16,1),nn.SiLU(),nn.Flatten(),nn.Linear(16*256,32))
        self.patch=nn.Conv2d(64,16,1)
        self.weight=nn.Conv2d(64,1,1)
    def forward(self,x):
        h=self.encode(((x-self.mu)/self.scale).clamp(-8.,8.))
        v=self.back(torch.cat([h,self.pos.expand(len(x),-1,-1,-1)],1))
        direct=self.direct(v).reshape(-1,2,16)
        if self.key=="direct":
            q=self.patch(v).flatten(2).transpose(1,2)
            a=direct
        else:
            f=self.signal(v).flatten(2).permute(2,0,1)
            g=self.head(self.stat).permute(1,2,0)
            q=(f@g).transpose(0,1)/math.sqrt(32)
            w=F.softplus(self.weight(v)).flatten(2)*self.region[None]
            w=w/w.sum(-1,keepdim=True).clamp_min(1.e-6)
            a=direct*.35+3.*(w@q)
        return demean(q,-1)+self.mu_local,demean(a,-1)*self.sigma[:,None]+self.mu_delta
def build(key,seed,rows,stat,local,delta):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    return Value(key,rows,stat[key],local,delta).cuda()
@torch.no_grad()
def predict(model,x):
    model.eval()
    return torch.cat([model(q)[1]for q in x.split(48)])
def setup():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
def fit(root,i,u,stat,y,z,raw,key,seed,mode):
    ident=name(key,seed,mode)
    path=root/(ident+".json")
    if path.exists():
        assert ar.stamp(root/(ident+".npz"))==ar.get(path)["sha"]
        return
    t=tick()
    model=build(key,seed,u,stat,y,z)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,foreach=True)
    rng=torch.Generator(device="cuda").manual_seed(seed*11+7)
    start=tick()
    j=0;elapsed=0.;last=0;step=0.
    while True:
        j+=1
        ids=torch.randint(d.N,(BATCH,),device=u.device,generator=rng)
        opt.zero_grad(set_to_none=True)
        a,b=model(u[ids])
        loss=F.smooth_l1_loss(a,y[ids],beta=.25)+F.smooth_l1_loss((b-z[ids])/model.sigma[:,None],torch.zeros_like(b),beta=.6)
        loss.backward()
        norm0=nn.utils.clip_grad_norm_(model.parameters(),1.)
        phase=j/STEPS if mode=="steps"else min(1.,(elapsed+(j-last-1)*step)/WALL)
        opt.param_groups[0]["lr"]=.001*min(1.,.1+j/70.)*(.10+.45*(1+math.cos(math.pi*phase)))
        opt.step()
        if j==1 or j%10==0 or elapsed>WALL-1. and mode=="clock":
            now=tick()-start
            step=(now-elapsed)/(j-last)if j>1 else 0.
            elapsed=now;last=j
            if (mode=="steps"and j==STEPS)or(mode=="clock"and elapsed>=WALL):break
    assert torch.isfinite(loss)and torch.isfinite(norm0)
    sec=tick()-start
    which=predict(model,u[d.N:]).argmin(-1)
    value=raw["loss"][:,d.N:].permute(1,2,0).gather(2,which[...,None]).mean(0)[:,0].tolist()
    sha=save(root/(ident+".npz"),**{k:v.detach().cpu().numpy()for k,v in model.state_dict().items()})
    r=dict(method=key,seed=seed,budget=mode,slot=i,steps=j,seconds=sec,setup=start-t,sha=sha,
           parameters=sum(p.numel()for p in model.parameters()),val_whole=value[0],val_center=value[1])
    ar.put(path,r)
    print("saved",i,ident,j,round(sec,2),np.round(value,6),flush=True)
def run(root,home,i):
    setup()
    t=tick()
    u,raw=read(home)
    stat=features(raw)
    y,z=patchloss(raw)
    for job in jobs(i):fit(root,i,u,stat,y,z,raw,*job)
    print("end",i,round(tick()-t,2),flush=True)
def summary(root,home):
    rows=[]
    for i in range(8):
        for k,s,b in jobs(i):
            tag=name(k,s,b)
            r=ar.get(root/(tag+".json"))
            assert (r["method"],r["seed"],r["budget"],r["slot"])==(k,s,b,i)
            assert ar.stamp(root/(tag+".npz"))==r["sha"]
            assert r["steps"]==STEPS if b=="steps"else r["seconds"]>=WALL
            rows.append(r)
    assert len(set((r["method"],r["seed"],r["budget"])for r in rows))==len(rows)==24
    table(root/"timing.csv",rows)
    ar.put(root/"sealed.json",dict(source=ar.stamp(home/d.ROOT/"sealed.json"),records=rows))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["timing.csv","sealed.json"],"pack459_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
