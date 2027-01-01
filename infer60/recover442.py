"""Common vessel histories, postprocessors, and observation-constrained corrections."""
import torch,math,numpy as np
from torch import nn
import torch.nn.functional as F
from . import bank441 as bank,geo434 as g,estimate439 as e
from .registry import ar
from .mesh303 import tick
# Pilot one fresh seed on validation only. The official choice comes in a separate record.
METHODS=("joint","unet","gradient","single","gated","detail","fista","adjoint")
def meta(home):
    src=home/bank.ROOT/"sealed.json"
    v=ar.get(src)
    assert v["source"]==ar.stamp(home/e.ROOT/"sealed.json")
    return v
def matrix(home,info,k):
    f=home/bank.ROOT/(k+".npz")
    assert ar.stamp(f)==info["files"][f.name]
    with np.load(f,allow_pickle=False)as z:return torch.from_numpy(z[z.files[0]]).cuda()
def load(home):
    info=meta(home)
    rows=torch.empty(info["n"],17,16384,device="cuda")
    for i,item in enumerate(info["records"]):
        f=home/bank.ROOT/f"part{i}.npz"
        assert ar.stamp(f)==item["features"]
        with np.load(f,allow_pickle=False)as z:
            rows[torch.from_numpy(z["ids"]).cuda()]=torch.from_numpy(z["features"]).cuda()
    a=g.load(home)[0]
    val=g.load(home,"val")[0]
    return rows,torch.cat([a,val]).flatten(1),len(a)
def norm(v):return nn.GroupNorm(8,v)
def conv(i,o,k=3,s=1):return nn.Conv2d(i,o,k,s,k//2,bias=True)
class Unit(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.z=nn.Sequential(norm(n),nn.SiLU(),conv(n,n),norm(n),nn.SiLU(),conv(n,n))
    def forward(self,x):return x+self.z(x)
class UNet(nn.Module):
    def __init__(self,n=32,inputs=32,out=3):
        super().__init__()
        self.f=nn.Sequential(conv(inputs,n),Unit(n))
        self.g=nn.Sequential(conv(n,2*n,3,2),Unit(2*n))
        self.b=nn.Sequential(conv(2*n,3*n,3,2),Unit(3*n),Unit(3*n),Unit(3*n))
        self.d=nn.Sequential(conv(5*n,2*n),Unit(2*n))
        self.u=nn.Sequential(conv(3*n,n),Unit(n),norm(n),nn.SiLU(),conv(n,out))
        nn.init.normal_(self.u[-1].weight,0.,.008)
        nn.init.zeros_(self.u[-1].bias)
    def forward(self,x):
        a=self.f(x)
        b=self.g(a)
        c=self.b(b)
        d=self.d(torch.cat([b,F.interpolate(c,scale_factor=2.,mode="nearest")],1))
        return self.u(torch.cat([a,F.interpolate(d,scale_factor=2.,mode="nearest")],1)).float().flatten(2)
class Decode(nn.Module):
    def __init__(self,home,key):
        super().__init__()
        self.key=key
        info=meta(home)
        self.fallback=5 if info["val"][5]<info["val"][12] else 12
        self.stats=torch.tensor([info["mean"],info["std"]],device="cuda").unsqueeze(-1)
        u=matrix(home,info,"stat")
        self.geom=((u-u.mean(1,keepdim=True))/u.std(1,keepdim=True).clamp_min(.005)).clamp(-4.,4.)
        self.mu=torch.tensor([0.,0.,0.],device="cuda")
        self.steps=2 if key in ("joint","gradient","gated","detail","repeat","no_map","no_gate","free","direct","diag","adaptive")else 1
        self.parts=nn.ModuleList(UNet(32 if self.steps==2 else 48)for _ in range(self.steps))
        # B=rho(G+rho I)^-1, a soft filter for unresolved modes.
        self.B={}
        if key in ("joint","single","gated","no_map","no_gate","adaptive"):
            levels=(0,1)if key in ("gated","adaptive")else (1,)
            self.B={j:matrix(home,info,f"B{j}")for j in levels}
        if key in ("gradient","diag"):
            G=matrix(home,info,"G")
            v=torch.ones(len(G),device="cuda")
            for _ in range(30):
                q=v@G;lam=q.norm();v=q/lam
            self.G=G/(1.1*lam)
            self.step=1./(1.1*lam)
    def apply_filter(self,q,i):
        with torch.autocast("cuda",enabled=False):return q.float()@self.B[i]
    def grad(self,q):
        with torch.autocast("cuda",enabled=False):return q.float()@self.G
    def forward(self,x,record=False):
        key=self.key
        raw=(x-self.stats[0])/self.stats[1]
        seed=x[:,self.fallback]
        if key in ("adjoint","fista"):
            last=2 if key=="adjoint"else 6
            raw=torch.cat([raw[:,:last],torch.zeros_like(raw[:,last:])],1)
            seed=x[:,0] if last==2 else x[:,5]
        history=raw.clamp(-10.,10.)
        stat=self.geom.expand(len(x),-1,-1)
        if key in ("no_map","adjoint","fista","direct"):stat=stat*0.
        offset=x[:,12]
        residual=x[:,14]
        current=seed
        stages=[]
        for j,block in enumerate(self.parts):
            # One feature at the current iterate and a signed channel for new information.
            diff=current-offset
            if key in ("adjoint","fista"):hint=torch.zeros_like(current)
            elif key in ("gradient","diag"):hint=x[:,16]*self.step-self.grad(diff)
            elif self.B:hint=residual+self.apply_filter(diff,1)-diff
            else:hint=current-seed
            aux=torch.stack([current*2.-.4,(hint*16.).clamp(-6.,6.)],1)
            inputs=torch.cat([history,stat,aux],1).view(len(x),32,128,128).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                update,atten,pref=block(inputs).unbind(1)
            proposal=current+.16*update
            delta=proposal-offset
            if key in ("joint","no_map","no_gate","single"):
                fixed=offset+residual+self.apply_filter(delta,1)
                ratio=(atten+1.).sigmoid()if key!="no_gate"else 1.
                next0=proposal+ratio*(fixed-proposal)
            elif key in ("gated","adaptive"):
                fine=offset+x[:,13]+self.apply_filter(delta,0)
                mid=offset+residual+self.apply_filter(delta,1)
                correction=torch.lerp(mid,fine,pref.sigmoid())
                next0=proposal+(atten+.75).sigmoid()*(correction-proposal)
            elif key=="gradient":
                next0=proposal+(atten+.75).sigmoid()*(x[:,16]*self.step-self.grad(delta))
            elif key=="detail":
                next0=proposal+.075*atten*pref.tanh()
            else:next0=proposal
            current=next0.clamp(-.15,1.15)
            stages.append(current)
        return stages if record else current.clamp(0.,1.)
def loss(stages,x):
    def score(pred):
        e=pred-x
        a=e.view(-1,128,128)
        edge=.5*((a[:,1:]-a[:,:-1]).abs().mean()+(a[:,:,1:]-a[:,:,:-1]).abs().mean())
        return e.square().mean()*12.+.37*e.abs().mean()+.14*edge
    return score(stages[-1])+(.22*score(stages[0])if len(stages)>1 else 0.)
def build(home,key,seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    model=Decode(home,key)
    return model.cuda().to(memory_format=torch.channels_last)
@torch.no_grad()
def test(model,features,truth=None):
    model.eval()
    t=tick()
    pred=torch.cat([model(q)for q in features.split(16)])
    sec=tick()-t
    assert torch.isfinite(pred).all()
    if truth is None:return pred,sec
    er=pred-truth
    rel=er.norm(dim=1)/truth.norm(dim=1)
    return dict(relative=float(rel.mean()),mae=float(er.abs().mean()),median=float(rel.median()),inference=sec)
