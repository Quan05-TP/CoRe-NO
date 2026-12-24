"""Bayesian proposal of executable exterior-to-interior transfers.

This candidate stage runs once per observed history. Its setup, including
source moments and dictionary construction, is inside the training clock.
Only casewise likelihoods enter the decision. No batch statistics.
"""
import numpy as np
import torch
from torch import nn
from . import families as K


def null_rows():
    return [(np.eye(75),np.zeros((75,16)))]*3


@torch.no_grad()
def moment(data):
    if data is None:
        return null_rows()
    out=[]
    for group in data:
        n=0
        g=torch.zeros(75,91,dtype=torch.double,device=group.device)
        for raw in group[:98304].split(8192):
            v=raw.flatten(0,1)
            x=v[:,:75].double()
            a=x-x.mean(1,keepdim=True)
            pair=torch.cat([a,v[:,75+K.I.CORE].double()],1)
            z=pair/a.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-10)
            g+=z[:,:75].T@z
            n+=len(v)
        q=(g/n).cpu().numpy()
        out.append((q[:,:75],q[:,75:]))
    return out


def numbers(mode,stats,control="Full"):
    parts=list(K.bank(mode,stats))
    if control=="Dephase":
        # Randomize launch phase, retaining the same spatial power,
        # speed, observation noise and sensor locations.
        lookup={k:(p,d,a) for k,p,d,a in parts}
        def change(q):
            k=q[0]
            if k[0]=="periodic":
                m=(k[0],k[1],None,*k[3:])
                return k,*lookup[m]
            return q
        parts=list(map(change,parts))
    return parts


class Context(nn.Module):
    groups=("fitted","periodic","drift","rough")

    def __init__(self,mode,data,control="Full"):
        super().__init__()
        parts=numbers(mode,moment(data),control)
        self.lengths=tuple(sum(int(k[0]==name)for k,*_ in parts) for name in self.groups)
        assert [k[0] for k,*_ in parts]==[k for k,n in zip(self.groups,self.lengths) for _ in range(n)]
        def features(j):
            a=np.stack([q[j] for q in parts])
            return torch.from_numpy(a.transpose(1,0,2).copy()).reshape(75,-1)
        # Precision scoring in double. The periodic launch and the nuisance
        # level can give badly conditioned observation blocks.
        self.register_buffer("precision",features(1),persistent=False)
        self.register_buffer("volume",torch.as_tensor([q[2] for q in parts],dtype=torch.double),persistent=False)
        self.register_buffer("gain",features(3),persistent=False)
        # Only the first nine entries depend on training labels.
        self.register_buffer("learn_precision",self.precision[:,:75*9].clone())
        self.register_buffer("learn_volume",self.volume[:9].clone())
        self.register_buffer("learn_gain",self.gain[:,:16*9].clone())
        self.register_buffer("speed",torch.tensor([k[1] if k[0]=="periodic" else 0.
                                                  for k,*_ in parts],dtype=torch.double))
        self.register_buffer("phase",torch.tensor([int(k[0]=="periodic" and k[2] is not None)
                                                  for k,*_ in parts],dtype=torch.double))
        self.register_buffer("scale",torch.tensor([k[3] if k[0]=="drift" else 0.
                                                  for k,*_ in parts],dtype=torch.double))
        self.register_buffer("roll",torch.tensor([int(k[0]=="drift" and k[4]!=0.)
                                                  for k,*_ in parts],dtype=torch.double))

    def forward(self,x):
        a=x.double()
        a=a-a.mean(1,keepdim=True)
        r=a.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-18)
        v=a/r
        # Persist the fitted part. The rest is a deterministic analytic basis.
        p=torch.cat((self.learn_precision,self.precision[:,675:]),1)
        y=torch.cat((self.learn_gain,self.gain[:,144:]),1)
        ld=torch.cat((self.learn_volume,self.volume[9:]))
        energy=((v@p).view(len(x),-1,75)*v[:,None]).sum(2)
        evidence=-.5*(ld+74.*(energy.clamp_min(1.e-7)/74.).log())
        outputs=(a@y).view(len(x),-1,16)
        return evidence,outputs

    def distribution(self,energy,response,temp=.6):
        el=energy.split(self.lengths,1)
        z=response.split(self.lengths,1)
        weights=tuple(torch.softmax(temp*e,1) for e in el)
        mu=lambda t,p:(t*p.unsqueeze(2)).sum(1)
        avg=torch.stack([mu(t,p)for t,p in zip(z,weights)],1)
        second=torch.stack([mu(t.square(),p)for t,p in zip(z,weights)],1)
        score=torch.stack([a.max(1).values for a in el],1)
        params=torch.stack((self.speed,self.phase,self.scale,self.roll),1)
        props=torch.cat(weights,1)@params
        return score,avg,second,props


def screen(mode,data,moments,target):
    viewer=Context(mode,None)
    rows=numbers(mode,moments)
    for j,f in enumerate(("learn_precision","learn_volume","learn_gain"),1):
        a=np.stack([q[j]for q in rows[:9]])
        if j!=2:
            a=a.transpose(1,0,2).reshape(75,-1)
        getattr(viewer,f).copy_(torch.from_numpy(a))
    save={}
    for k,(x,y)in data.items():
        obs=torch.as_tensor(x)
        ev,out=viewer(obs)
        values=viewer.distribution(ev,out)
        for name,v in zip(("likelihood","mu","second","context"),values):
            save[k+"_"+name]=v.numpy()
        risk=lambda a:np.linalg.norm(a,axis=-1).mean(0)
        score=100.*(1.-risk(y[:,None]-values[1].numpy())/risk(y))
        print(k,np.round(np.median(values[0].numpy(),0),1),
              np.round(score,2),np.round(values[3].mean(0).numpy(),2),flush=True)
    np.savez(target,**save)
