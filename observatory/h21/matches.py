"""Budgeted comparison on exactly the same 75 archived values and training data.

Each static array is its own trial. Dynamic arrays are tested separately.
Every entrant receives the same twelve simulation sources and has access
to the same auxiliary labels. Endpoint-only models may ignore these labels.
"""
import time
import torch
from torch import nn
import numpy as np
from ..h15 import fit as F,kernels
from ..h17 import bounded
from ..h18 import losses,optim
from ..h19 import matrix as M
from ..h20 import stream as S,fit,carrier as C
from . import radii as R,shell as H,aligned as A

# Legacy models have the original, architecture-specific encoders.
# New models can only fill the columns in the registered geometry.
MODES=S.PLANS
TARGETS=("Full-pace-coherent","First-pace-coherent","Full-pace-direct","First-pace-direct",
         "Shuffle-pace-coherent","Point-pace-coherent","Full-pace-fixed",
         "Full-pace-flat","Full-pace-noscale","Full-equal-coherent")
RADII=("Signed-pace-coherent","Weak-pace-coherent","Joint-pace-coherent",
       "Signed-pace-direct","Score-pace-direct","Shuffle-pace-direct")
LEGACY=("Flow.Free","Flow.Joint","Dispatch.NoLaw","Opening.Free","Opening.Kinetic",
        "Dual.Free","Dual.Transfer","Arrival.Fixed","Arrival.Joint","Passage.Fixed",
        "Passage.Rigid","Caustic.Joint","Shelter.Joint","Rim.Joint","Transfer.Joint")
SHELLS=tuple("Shell."+k+"-pace-coherent"for k in
             ("Move","Free","NoLevel"))
ALIGNED=tuple("Aligned."+r for r in A.RULES)
NEURAL=ALIGNED+TARGETS+RADII+SHELLS+LEGACY+M.STD
FIXED=1024
BATCH=288
CAP=27.

def data(out,mode,device="cuda"):
    ids=S.IDS[mode]
    rows={}
    sizes={}
    for k in ("fit","dev","cal","design"):
        w,n=fit.read(out,k,device)
        z=w[:,ids]
        rows[k]=[(x.contiguous(),y.contiguous())
                 for x,y in zip(z.split(n.tolist()),w[:,S.N:].split(n.tolist()))]
        sizes[k]=n
    f=torch.as_tensor(np.load(out/"motion.npy").reshape(-1,500),device=device)
    rows["aux"]={6+i:u for i,u in enumerate(f.split(sizes['fit'][6:].tolist()))}
    for i in rows["aux"]:
        x,y=rows["fit"][i]
        h=rows["aux"][i].reshape(len(y),5,10,10)
        if not torch.equal(h[:,-1,3:7,3:7].flatten(1),y):raise ValueError("misaligned")
        if not torch.equal(x[::2,:8],x[1::2,8:16]):raise ValueError("views")
    return rows

def inputs(x,mode,device="cuda"):
    u=torch.as_tensor(x[:,S.IDS[mode]],device=device,dtype=torch.float32)
    if u.shape!=(len(x),75)or not torch.isfinite(u).all():raise ValueError("inputs")
    return u

class Array(nn.Module):
    def __init__(self,mode,model):
        super().__init__()
        self.net=model
        pos=S.IDS[mode]
        lookup=np.full(S.N,S.BUDGET)
        lookup[pos]=np.arange(S.BUDGET)
        self.register_buffer("where",torch.as_tensor(lookup,dtype=torch.long))
        self.register_buffer("available",self.where<S.BUDGET)
    def expand(self,z):
        x=torch.cat((z,torch.zeros_like(z[:,:1])),1)[:,self.where]
        return x,self.available.expand(len(z),-1)
    def forward(self,z):
        x,m=self.expand(z)
        return self.net(x,m)
    def loss(self,z,y,n):
        x,m=self.expand(z)
        w=torch.cat((x,y[:,:16]),1)
        aux=y[-n:,16:516]
        if isinstance(self.net,R.Rays):return R.training(self.net,w,m,n,aux)
        if isinstance(self.net,H.Shell):return H.learn(self.net,w,m,n,aux)
        return C.fast_risk(self.net,w,m,n,aux)

def native(k):
    return k in TARGETS or k in RADII or k in SHELLS

def build(arm,mode,d):
    if arm in ALIGNED:return A.Model(mode,arm.split(".")[1],d)
    if arm in TARGETS:return Array(mode,C.make(arm))
    if arm in RADII:return Array(mode,R.Rays(arm))
    if arm in SHELLS:return Array(mode,H.Shell(arm.split(".")[1]))
    if arm not in NEURAL:raise ValueError(arm)
    return M.network(mode,arm,d)

def tasks(arm,d,batch=BATCH):
    npaired=len(d["aux"])
    n=batch*npaired//len(d["fit"])
    many=losses.dense_rows(d,npaired) if native(arm)or arm in ALIGNED or M.dense(arm)else d["fit"]
    def run(m,z,y):
        if arm in ALIGNED:return A.learning(m,z,y,n)
        if native(arm):return m.loss(z,y,n)
        return losses.learn(m,z,y,n,n,M.split(arm)[1])
    return many,run if native(arm)or arm in ALIGNED or M.dense(arm)else None,npaired

def train(arm,mode,d,seed,seconds=CAP,fixed=FIXED):
    F.seedall(seed)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin=time.monotonic()
    m=build(arm,mode,d).cuda()
    many,objective,npaired=tasks(arm,d)
    rec,best,early=optim.train(m,many,d["dev"],seed,arm,cap=seconds,base=F.elapsed(begin),
            batch=BATCH,limit=500000,formal=True,fixed_steps=fixed,warm_lr=M.LR,anneal=True,
            objective=objective,npaired=npaired)
    if early is None or rec["chosen"]<=0 or max(s[1]for s in rec["checks"])>seconds:
        raise ValueError(("missing fixed snapshot or budget violation",arm,rec["steps"]))
    rec.update(mode=mode,peak=torch.cuda.max_memory_allocated(),dense=bool(objective)and not arm.startswith("Score-"))
    return m,best,early,rec

@torch.no_grad()
def forecast(m,u):
    m.eval()
    z,s=F.norm(u)
    a=F.evaluate(m,z)*s
    if not torch.isfinite(a).all()or a.shape!=(len(z),S.Y):raise ValueError("invalid output")
    return a

def methods(mode,d,u,key):
    if key not in M.ANALYTIC:raise ValueError(key)
    if key=="BoundedAKR":
        p=bounded.predict(mode,d["fit"],d["dev"],u)
        return {key:p}
    return kernels.predict(mode,d,u,[key])
