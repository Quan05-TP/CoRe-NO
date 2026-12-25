"""Offline simulators for comparing 75-scalar designs on common draws.

Only the design module sees 333 locations during source acquisition.
Before any evaluation, copy exactly the selected readings for each
predictor. Rotated and translated views always share their run group.
"""
import math
import numpy as np
import torch
from resolve31 import clock_test as C, sensor_pairs as S, scatter
from escape30 import curriculum


def read_frames(q):
    assert q.shape[-3:]==(7,20,20)
    i,j,t=torch.tensor(S.measurements()[0].T,device=q.device,dtype=torch.long)
    x=q[...,4+t,i,j]
    y=torch.diff(q[...,2:,8:12,5:15],dim=-3).flatten(-3)
    v=torch.cat((x,y),-1)
    assert v.shape[-1]==493
    assert torch.isfinite(v).all()
    return v


class Flow(C.Reference):
    def draw(self,a,c):
        # Deliberately vary the unknown coefficients, size and speed.
        bounds={(1.38,4.6):(2.9,4.55),(.75,1.23):(.89,1.11),
                (-.7,.45):(-.55,.09),(4.65,6.7):(4.88,5.45),
                (.86,3.6):(.18,.79)}
        return super(C.Reference,self).draw(*bounds.get((a,c),(a,c)))

    def views(self,shifts):
        # Obtain independent offsets by cyclic shifts of full fields.
        # Vertical sections retain the direction of gravity.
        v=self.real(self.q[:,3:])[:,0,:,:,:self.m+1]
        temp=.5*(v[...,1:]+v[...,:-1])+1.-self.z
        n,h=self.n,self.m
        i,j,l=shifts.unbind(-1)
        rows=torch.arange(self.b,device=v.device)[:,None,None,None]
        line=torch.arange(n,device=v.device)
        x=(line[None,None,:,None]+i[:,:,None,None])%n
        y=(line[None,None,None,:]+j[:,:,None,None])%n
        z=l[:,:,None,None]
        layer=(temp[rows,x,y,z]+temp[rows,x,y,z+1])*.5
        upright=temp[rows[:,:,:,0],x[:,:,:,0],j[:,:,None]]
        assert upright.shape==(self.b,i.shape[1],n,h)
        a=self.psi@layer@self.psi.T
        b=self.psi@upright@self.zeta.T
        return torch.stack((a,b),2)


@torch.no_grad()
def convection(dest,seed,batches,side=24,h=16,batch=32,copies=16,
               varied=True,device="cuda",gaps=(40,20,32),skip=0):
    torch.set_num_threads(1)
    with curriculum.exact():
        sim=Flow(batch,device,seed,side,h)
        if not varied:sim.draw=C.Reference.draw.__get__(sim)
        bank=[]
        metadata=[]
        for b in range(skip+batches):
            sim.reset()
            warm=(530,920,1400,1750)[b%4]
            sample=lambda n:torch.randint(n,(batch,copies),generator=sim.g,device=device)
            z=int(round(.23*h))
            pos=torch.stack([sample(side),sample(side),sample(h-2*z-1)+z],-1)
            if b<skip:continue
            ages=[warm+j*g for g in gaps for j in range(-4,3)]
            states={}
            relevant=set(ages)
            for step in range(max(ages)+1):
                if step in relevant:states[step]=sim.views(pos)
                if step!=max(ages):sim.step()
            runs=[]
            for g in gaps:
                q=torch.stack([states[warm+j*g]for j in range(-4,3)],3)
                runs.append(read_frames(q).cpu().numpy())
            data=np.stack(runs,1)
            assert data.shape==(batch,len(gaps),copies,2,493)
            assert np.max(abs(data))<4.
            bank.append(data)
            assert max(sim.error())<5.e-5
            metadata.extend([warm]*batch)
            print("flow",b+1,batches,seed+0,round(float(np.std(data[...,333:])),6),flush=True)
        store(dest,np.concatenate(bank,0),seed,side=side,h=h,ages=metadata,
              gaps=np.asarray(gaps),varied=varied)


def store(dest,values,seed,**details):
    assert not dest.is_file()
    assert np.isfinite(values).all()
    assert values.shape[-1]==493 and values.dtype==np.float32
    tmp=dest.with_suffix(".partial")
    with tmp.open("wb")as f:
        np.savez(f,values=values,seed=seed,**details)
    tmp.rename(dest)
