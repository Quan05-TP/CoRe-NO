"""Distinguish transferable directions from transferable amplitudes.

A positively oriented correction need not be used at full length. A
nonpositive estimated direction is rejected. Scores are learned from
source scenes, not distribution-free certificates for a new system.
"""
from pathlib import Path
import numpy as np
import torch,sys,time
from torch import nn
from torch.nn import functional as F
from reach53.frames import dct
from reach53.budget import configure,fit,purge
from reach53.schedule import snapshot,validate_record
from reach53.frontier_train import restore
from . import evidence72 as e,build72 as build,fit as bank
from .registry import ar,TICKS

FIT="signed72a"
SEED=7219810
RATE=.00054
LIMIT=34.
STEPS=12288
MAIN="Projection"
HEADS=(MAIN,"SameBand","NoAudit","NoPast","NoSpectrum","NoResidual","SoftChoice","FreeField")
K=e.K
L=e.L
CONTEXT=e.INPUT-16*K


def norm(z):
    return (z.square().mean(-1)+1.e-10).sqrt()


def ctr(z):return z-z.mean(-1,True)


def matrices():
    m=dct().astype("d")
    q=np.linalg.qr(m)[0]
    ix=np.cumsum((0,)+e.BANDS)
    return np.stack([q[:,a:b]@q[:,a:b].T for a,b in zip(ix,ix[1:])]).astype("f")


def stage_mask(mask,blocked):
    # Zero all features involving a removed vertex, including cross terms.
    for j in blocked:
        gram=mask[e.POLICY+14:e.POLICY+14+L*K*K].view(L,K,K)
        gram[:,:,j]=0.
        gram[:,j]=0.
        for i in range(2):
            start=e.PILOT+i*L*(3*K+1)
            mask[start:start+2*L*K].view(L,2,K)[:,:,j]=0.
            start+=2*L*K
            mask[start:start+L*K].view(L,K)[:,j]=0.
        start=e.PILOT+2*L*(3*K+1)
        mask[start:start+L*K].view(L,K)[:,j]=0.
        start+=L*K
        old=mask[start:start+K*K].view(K,K)
        old[j]=0.
        old[:,j]=0.
        if j==2:mask[start+K*K:start+K*K+6]=0.


class Project(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in HEADS
        self.name=name
        keep=torch.ones(CONTEXT)
        allow=torch.ones(K)
        if name in ("NoPast","NoAudit"):
            keep[e.PILOT:e.POLICY]=0.
        if name in ("NoPast","NoSpectrum"):allow[2]=0.
        if name in ("NoPast","NoResidual"):allow[3]=0.
        stage_mask(keep,torch.where(allow==0)[0].tolist())
        self.register_buffer("keep",keep)
        self.register_buffer("allow",allow)
        self.register_buffer("P",torch.as_tensor(matrices()))
        self.trunk=nn.Sequential(nn.Linear(CONTEXT,256),nn.SiLU(),
            nn.Linear(256,192),nn.SiLU(),nn.Linear(192,L*(K+2)+3))
        if name=="FreeField":
            self.raw=nn.Sequential(nn.Linear(16*K,144,bias=False),nn.Tanh(),
                              nn.Linear(144,16,bias=False))

    def compute(self,rows):
        x,z=rows.split((CONTEXT,K*16),-1)
        bank=z.reshape(-1,K,16)*self.allow[None,:,None]
        f=self.trunk(x*self.keep)
        score=f[:,:-3].reshape(-1,L,K+2)
        if self.name=="SameBand":score=score.mean(1,True).expand(-1,L,-1)
        coeff=score[:,:,:K]+(self.allow-1.)*1.e4
        p=coeff.softmax(-1)
        if self.name=="SoftChoice":
            gain=coeff[:,:,0]*0.+1.
        else:
            # Smooth gradients while learning the boundary. At deployment
            # stay inside the nominated interval [0,1.5].
            raw=.85+.35*score[:,:,K]
            gain=raw.clamp(0.,1.5)
        proposal=(p@bank)
        comps=torch.einsum("bld,ldh->blh",proposal,self.P)
        out=(gain[:,:,None]*comps).sum(1)
        if self.name=="FreeField":out=self.raw(z)
        return out,p,gain,score[:,:,-1],f[:,-3:],comps

    def forward(self,rows):
        out,p,gain,skill,aux,_=self.compute(rows)
        return out,torch.cat((p.flatten(1),gain,skill.sigmoid(),aux.sigmoid()),1)


def targets(y,out,raw,P):
    yc,pc=ctr(y),ctr(out)
    pairs=(norm(yc-pc)<norm(yc),norm(y-out)<norm(y),norm(yc-pc)<norm(yc-ctr(raw)))
    return torch.stack(pairs,-1).float()


def loss(net,rows,weight=.36):
    y=rows[:,-16:]
    x=rows[:,:-16]
    z,p,gain,margin,odds,comps=net.compute(x)
    with torch.no_grad():
        # Objective normalization is shared across ablations. It only
        # affects supervised training, never held-out field predictions.
        sy=norm(y).clamp_min(.002)
        ac=norm(ctr(y)).clamp_min(.0003)
        f=(.035+sy*.15).clamp_max(100.)
        g=(.0015+.025*sy+.14*ac).clamp_max(100.)
        f=torch.maximum(f,.04*sy)
        g=torch.maximum(g,.04*ac)
        anchor=x[:,CONTEXT:CONTEXT+16]
        wins=targets(y,z,anchor,net.P)
        parts=torch.einsum("bd,ldh->blh",y,net.P)
        true=(norm(parts-gain[:,:,None]*comps)<norm(parts)).float()
    risk=.80*norm(ctr(y-z))/g+.20*norm(y-z)/f
    scored=F.binary_cross_entropy_with_logits(margin,true)+F.binary_cross_entropy_with_logits(odds,wins)
    return risk.mean()+.15*scored


def folder(home,i,t):
    return home/FIT/t/str(i)


def verify(home,i,t,k):
    root=folder(home,i,t)
    data=ar.get(root/"source.json")
    f=root/(k+".json")
    rec=ar.get(f)
    validate_record(rec,k,SEED+i,RATE,LIMIT,STEPS)
    assert data["tick"]==t and rec["key"]==data["key"] and rec["proof"]==data["proof"]
    assert data["proof"]==ar.stamp(home/build.BUILD/str(i)/"proof.json")
    assert rec["file"]==ar.stamp(f.with_suffix(".pt"))
    return rec,f


def get(home,i,t,k=MAIN,device="cuda"):
    d,f=verify(home,i,t,k)
    return restore(Project(k),f,t,device),d


def run(home,i):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    opts=dict(factory=Project,loss_fn=loss,lr=RATE,batch=128)
    draws=set()
    for t in TICKS:
        dest=folder(home,i,t)
        dest.mkdir(parents=True,exist_ok=True)
        z,source=build.read(home,i,t)
        ar.put(dest/"source.json",source)
        fit(MAIN,z,SEED+7191,limit=5.,steps=128,**opts)
        for k in (MAIN,*bank.sequence(HEADS[1:],i)):
            purge()
            f=dest/(k+".json")
            if not f.exists():
                net,s,w=fit(k,z,SEED+i,limit=LIMIT,steps=STEPS,**opts)
                ar.put(f,dict(key=source["key"],proof=source["proof"],stats=s,
                       file=snapshot(f.with_suffix(".pt"),w)))
                del net,w
            d,_=verify(home,i,t,k)
            draws.add(d["stats"]["draw"])
            assert len(draws)==1
            print("complete",i,t,k,d["stats"]["used"],flush=True)
        del z
        purge()
    print("end",i,flush=True)


if __name__=="__main__":
    task,i,root=sys.argv[1:]
    assert task==FIT
    run(Path(root),int(i))
