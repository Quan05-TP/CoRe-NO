"""Source-only clock intervention with a fixed hidden state at the cutoff.

Both the past and forecast horizon vary. All readout tasks use a
temperature slice alone. Every view of an initial state is a cluster.
This file is unrelated to the scheduled H31 weights or measurements.
"""
import math
import numpy as np
import torch
from escape30 import curriculum
from . import plates,plan as A

CADENCE=(5,10,20,40)
STEP=1./80.


class Reference(plates.Plates):
    # Fixed coefficients and box. No supervision from an external
    # simulation. Use a low pass filter and weak top-mode dissipation.
    def draw(self,a,c):
        v=super().draw(a,c)
        fixed={(1.38,4.6):3.9,(.75,1.23):1.,(-.7,.45):math.log(.7),
               (4.65,6.7):5.,(.86,3.6):.27}
        if (a,c) in fixed:v.fill_(fixed[a,c])
        return v

    def reset(self):
        super().reset()
        self.time.fill_(STEP)

    def views(self):
        # Two horizontal slices sampled at mirror heights and two
        # vertical slices at different horizontal cross sections.
        v=self.real(self.q[:,3:])[:,0,:,:,:self.m+1]
        temp=.5*(v[...,1:]+v[...,:-1])+1.-self.z
        n,h=self.n,self.m
        z0=int(np.round(.64*h-1.))
        z1=h-z0-2
        left=temp[:,:,n//4,:]
        right=temp[:,:,3*n//4,:]
        q=temp[...,z0:z0+2].mean(-1)
        r=temp[...,z1:z1+2].mean(-1)
        hor=self.psi@torch.stack([q,r],1)@self.psi.T
        vert=self.psi@torch.stack([left,right],1)@self.zeta.T
        return torch.cat([hor,vert],1)

    def read_fixed(self,warm,distances=CADENCE):
        self.reset()
        count=4*max(distances)
        assert warm>=count
        assert self.time.max()==STEP and self.time.min()==STEP
        phases=set(warm+d*j for j in range(-4,3)for d in distances)
        states={}
        for j in range(max(phases)+1):
            if j in phases:states[j]=self.views()
            if j<max(phases):self.step()
        times=[]
        i,j,t=torch.as_tensor(A.I.sites()[A.I.arrays()[A.MODE]],device=self.device).T.long()
        for d in distances:
            f=torch.stack([states[warm+k*d]for k in range(-4,3)],2)
            x=f[:,:,4+t,i,j]
            y=torch.diff(f[:,:,2:,8:12,5:15],dim=2).flatten(2)
            times.append(torch.cat([x,y],2))
        out=torch.stack(times,1)
        assert torch.equal(out[:,:,:,:8],out[:,:1,:,:8].expand(-1,len(distances),-1,-1))
        assert out.shape==(self.b,len(distances),4,235)
        assert torch.isfinite(out).all() and out.abs().max()<4.
        assert max(self.error())<5.e-5
        return out


@torch.no_grad()
def simulate(path,n=128,batch=16,side=32,h=20,seed=3189411,device="cuda"):
    assert n%batch==0 and n//batch>=2
    torch.set_num_threads(1)
    with curriculum.exact():
        sim=Reference(batch,device,seed,side,h)
        data=[]
        ages=[]
        for b in range(n//batch):
            age=(500,880,1280,1720)[b%4]
            z=sim.read_fixed(age)
            data.append(z.cpu().numpy())
            ages.extend([age]*batch)
            print("age",age,len(ages),np.round(sim.error(),8),float(z.abs().max()),flush=True)
    np.savez(path,values=np.concatenate(data),n=n,side=side,h=h,seed=seed,
             ages=np.asarray(ages),intervals=np.array(CADENCE)*STEP)
