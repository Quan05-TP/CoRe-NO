"""Conditional propagation nuisance profiles on H441 Vessel data.

No measurement beyond the acquired histories is required. The template for
the local linearized nuisance is computed independently on each record.
"""
from pathlib import Path
import math, time, argparse
import torch
import numpy as np
from infer60 import bank441, geo434, resolvent438 as r, recover442 as q, visible445, test443
from infer60.registry import ar,save
from mechanism import features

ARMS=('reference','gainshift','clock','profile','shuffled','penalty','matched','unrolled')
SEEDS=(141831,67303,116177)
RHO=.05

def tangent(s):
    # Real/imag spectral representation of a differential delay and gain.
    f=s.view(len(s),32,160,2)
    w=torch.arange(160,device=s.device)*(-2.*math.pi/1800)
    phase=torch.stack((-f[...,1],f[...,0]),-1)*w[None,None,:,None]
    # Four receiver sectors form an approximation to smooth instrument error.
    mask=torch.eye(4,device=s.device).repeat_interleave(8,dim=1)
    return (torch.stack((phase,f),1).unsqueeze(2)*mask[None,None,:,:,None,None]).reshape(len(s),8,-1)

@torch.no_grad()
def prepare(home,full,B,mode,measured=None):
    cfg=bank441.config(home)["pick"]
    joint=r.Joint(home,cfg["kind"],cfg["mode"],make_gram=False)
    waves=measured if measured is not None else torch.cat((geo434.load(home)[1],geo434.load(home,"val")[1]))
    if full:
        assert measured is None
        waves=torch.cat((waves,visible445.load(home/visible445.ROOT)))
    pieces=[]
    for batch in waves.split(32):
        raw=r.features(batch)
        s=raw-joint.bias
        y=joint.white(s)/math.sqrt(joint.trace)
        t=tangent(s)
        if mode=='clock':t=t[:,:4]
        k=t.shape[1]
        t=joint.white(t.flatten(0,1)).view_as(t)/math.sqrt(joint.trace)
        t=t/t.norm(dim=2,keepdim=True).clamp_min(1e-8)
        H=(t.flatten(0,1)@joint.M).view(len(s),k,-1)
        D=((H.flatten(0,1)@B)/RHO).view_as(H)
        K=t@t.transpose(1,2)-D@H.transpose(1,2)
        pen=.15 if mode=="penalty" else .015
        L=torch.linalg.cholesky(.5*(K+K.transpose(1,2))+
               pen*torch.eye(k,device=t.device))
        def solve(a):
            return torch.linalg.solve_triangular(L,a,upper=False)
        # In row notation E=L^-1 T^T A Q, F=L^-1 T^T A and c=L^-1 T^T y.
        E=solve(D)
        F=solve(H)
        c=solve(t@y.unsqueeze(2))
        assert torch.isfinite(E).all()
        pieces.append((E,F,c))
    E,F,c=[torch.cat(v,0) for v in zip(*pieces)]
    return E,F,c

def contrast(E):
    # Pixel variance increment and contrast increments, in local units.
    u=E.view(*E.shape[:2],128,128)
    d0=u.square().sum(1)
    out=[d0]
    for step in (1,4,12):
        for axis in ((1,0),(0,1),(1,1),(1,-1)):
            shift=tuple(step*a for a in axis)
            a,b=shift
            other=u.roll((-a,-b),(-2,-1))
            if a: other[...,-a:,:]=u[...,-a:,:]
            if b>0: other[...,-b:]=u[...,-b:]
            if b<0: other[...,:-b]=u[...,:-b]
            out.append(.5*(u-other).square().sum(1))
    return torch.stack(out,1).flatten(2)*RHO

class Operator(q.Decode):
    def __init__(self,home,key):
        super().__init__(home,'joint')
        self.key=key
        self.coord=features(self.geom,'coord')
        self.base=features(self.geom,'dir')
        self.parts=torch.nn.ModuleList([q.UNet(32,48),q.UNet(32,48)])
        self.robust=key in ('gainshift','clock','profile','penalty','unrolled')
        self.hints=key in ('gainshift','clock','shuffled','matched','penalty','unrolled')
        self.G=q.matrix(home,q.meta(home),'G')
        v=torch.ones(len(self.G),device='cuda')
        for _ in range(30):
            o=v@self.G
            scale=o.norm()
            v=o/scale
        self.step=1./(1.1*scale)
        self.G*=self.step
    def attach(self,E,F,c,standard=None):
        self.E,self.F,self.c=E,F,c
        s=torch.cat([contrast(t) for t in E.split(24)])
        value=torch.log(s+1.e-7)
        if standard is None:
            assert len(value)>=2520
            a=value[:2520].mean(dim=(0,2),keepdim=True)
            b=value[:2520].std(dim=(0,2),keepdim=True).clamp_min(.01)
        else:
            a,b=standard
        self.standard=(a,b)
        self.dynamic=((value-a)/b).clamp(-4.,4.)
        if self.key=='shuffled':
            # Shift each record itself. Never pair a validation example with a training example.
            self.dynamic=self.dynamic.view(len(s),13,128,128).roll((34,49),(-2,-1)).flatten(2)
    def apply_nuisance(self,z,i):
        v=self.c[i]-torch.bmm(self.F[i],z.unsqueeze(2))
        return torch.bmm(v.transpose(1,2),self.E[i])[:,0]
    def forward(self,x,record=False):
        i=x[:,17,0].long()
        x=x[:,:17]
        history=((x-self.stats[0])/self.stats[1]).clamp(-10.,10.)
        stat=self.coord.expand(len(x),-1,-1)
        aux_map=self.dynamic[i] if self.hints else self.base.expand(len(x),-1,-1)
        if self.key=='unrolled':
            aux_map=self.base.expand(len(x),-1,-1)
        current=x[:,self.fallback]
        offset=x[:,12]
        stages=[]
        for block in self.parts:
            diff=current-offset
            hint=x[:,16]*self.step-self.grad(diff)
            base=offset+x[:,14]+self.apply_filter(diff,1)
            delta=self.apply_nuisance(base,i) if self.robust else torch.zeros_like(base)
            aux=torch.stack([current*2.-.4,(hint*16.).clamp(-6.,6.),(delta*80.).clamp(-6.,6.),
                  ((base-current)*16.).clamp(-6.,6.),(current-x[:,5])*8.],1)
            inp=torch.cat([history,stat,aux_map,aux],1).view(len(x),48,128,128)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                change,gate,conf=block(inp.contiguous(memory_format=torch.channels_last)).unbind(1)
            proposal=current+.16*change
            u=offset+x[:,14]+self.apply_filter(proposal-offset,1)
            if self.robust:
                adjust=self.apply_nuisance(u,i)
                u=u-adjust*(1. if self.key in ('unrolled','profile') else (conf-.3).sigmoid())
            current=(proposal+(gate+1.).sigmoid()*(u-proposal)).clamp(-.15,1.15)
            stages.append(current)
        return stages if record else current.clamp(0,1)

def attach_ids(x):
    z=torch.arange(len(x),device=x.device,dtype=x.dtype)
    return torch.cat((x,z[:,None,None].expand(-1,1,x.size(-1))),1)

def run(home,root,slot,steps):
    key=ARMS[slot]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    x,y,n=q.load(home)
    data=attach_ids(x),y,n
    del x
    t=time.perf_counter()
    template=None
    for seed in SEEDS:
        label=f"{key}_{seed}"
        p=root/(label+".json")
        if p.exists():
            assert ar.get(p)['sha']==ar.stamp(root/(label+'.npz'))
            continue
        torch.manual_seed(seed)
        net=Operator(home,key).cuda().to(memory_format=torch.channels_last)
        if template is None:
            print("conditioning",slot,key,flush=True)
            template=prepare(home,False,net.B[1],key)
        net.attach(*template)
        torch.cuda.synchronize()
        print("ready",slot,key,round(time.perf_counter()-t,3),flush=True)
        fit=test443.train(net,*data,seed,steps,0.,16,label)
        pred,sec=q.test(net,data[0][n:])
        rel=(pred-y[n:]).norm(dim=1)/y[n:].norm(dim=1)
        sha=save(root/(label+'.npz'),relative=rel.cpu().numpy(),prediction=pred.cpu().numpy(),
            **{k:v.cpu().numpy()for k,v in net.state_dict().items()})
        row=dict(slot=slot,seed=seed,method=key,relative=float(rel.mean()),sha=sha,inference=sec,**fit)
        ar.put(p,row)
        print("end",row,flush=True)
        del net,pred,rel

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("slot",type=int,choices=range(8))
    p.add_argument("--steps",type=int,default=5600)
    a=p.parse_args()
    a.root.mkdir(exist_ok=True,parents=True)
    run(Path.cwd(),a.root,a.slot,a.steps)
